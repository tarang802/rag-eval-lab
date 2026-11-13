"""Persistence for corpus versions, chunk sets, runs and judge calls.

Two backends share one schema and one set of queries:

* ``SQLiteStore`` - zero setup, used by the test suite and for local runs.
* ``PostgresStore`` - PostgreSQL with pgvector; dense search runs in the
  database with exact cosine distance (no ANN index, so results are
  reproducible).

Visibility rule: a corpus version is staged first (documents written,
``published = false``) and only becomes visible when its first chunk set is
published. Publishing writes the chunks, their embeddings and both
``published`` flags in a single transaction, so a reader never sees a
half-built version.
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

from ragl.chunking import Chunk, chunk_set_content_hash
from ragl.corpus import CorpusSnapshot, Document, EmptyCorpusError
from ragl.hashing import hash_obj


class StoreError(RuntimeError):
    pass


@dataclass(frozen=True)
class CorpusVersion:
    id: int
    label: str
    manifest_hash: str
    published: bool


@dataclass(frozen=True)
class ChunkSet:
    id: int
    version_id: int
    chunker_name: str
    params: dict
    embedder: str  # "" when the chunk set carries no embeddings
    content_hash: str
    published: bool


@dataclass(frozen=True)
class StoredChunk:
    chunk_id: str
    doc_id: str
    start: int
    end: int
    text: str


SCHEMA = """
CREATE TABLE IF NOT EXISTS corpus_versions (
    id {serial},
    label TEXT NOT NULL UNIQUE,
    manifest_hash TEXT NOT NULL UNIQUE,
    published BOOLEAN NOT NULL DEFAULT FALSE,
    duplicates {json} NOT NULL
);
CREATE TABLE IF NOT EXISTS documents (
    version_id INTEGER NOT NULL REFERENCES corpus_versions(id),
    doc_id TEXT NOT NULL,
    path TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    text TEXT NOT NULL,
    PRIMARY KEY (version_id, doc_id)
);
CREATE TABLE IF NOT EXISTS chunk_sets (
    id {serial},
    version_id INTEGER NOT NULL REFERENCES corpus_versions(id),
    chunker_name TEXT NOT NULL,
    params {json} NOT NULL,
    params_hash TEXT NOT NULL,
    embedder TEXT NOT NULL DEFAULT '',
    content_hash TEXT NOT NULL,
    published BOOLEAN NOT NULL DEFAULT FALSE,
    UNIQUE (version_id, chunker_name, params_hash, embedder)
);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_set_id INTEGER NOT NULL REFERENCES chunk_sets(id),
    chunk_id TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    start_char INTEGER NOT NULL,
    end_char INTEGER NOT NULL,
    text_hash TEXT NOT NULL,
    text TEXT NOT NULL,
    embedding {vector},
    PRIMARY KEY (chunk_set_id, chunk_id)
);
CREATE TABLE IF NOT EXISTS runs (
    id {serial},
    name TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    config {json} NOT NULL,
    corpus_version TEXT NOT NULL,
    chunk_set INTEGER NOT NULL,
    retriever TEXT NOT NULL,
    k INTEGER NOT NULL,
    metrics {json} NOT NULL,
    result_hash TEXT NOT NULL,
    environment {json} NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS run_results (
    run_id INTEGER NOT NULL REFERENCES runs(id),
    question_id TEXT NOT NULL,
    split TEXT NOT NULL,
    status TEXT NOT NULL,
    ranked_chunk_ids {json} NOT NULL,
    gold_hit_rank INTEGER,
    scores {json} NOT NULL,
    detail {json} NOT NULL,
    latency_ms DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (run_id, question_id)
);
CREATE TABLE IF NOT EXISTS judge_cache (
    key TEXT PRIMARY KEY,
    model TEXT NOT NULL,
    prompt_hash TEXT NOT NULL,
    verdict TEXT NOT NULL,
    raw TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS judgments (
    judge_run_id TEXT NOT NULL,
    pair_id TEXT NOT NULL,
    question_id TEXT NOT NULL,
    answer_a TEXT NOT NULL,
    answer_b TEXT NOT NULL,
    position_order TEXT NOT NULL,
    verdict TEXT NOT NULL,
    PRIMARY KEY (judge_run_id, pair_id, position_order)
);
"""


class Store:
    """Backend-neutral queries. Subclasses supply the connection and dialect."""

    placeholder = "?"

    # -- dialect hooks -------------------------------------------------
    def _connect(self) -> Any:
        raise NotImplementedError

    def _schema(self) -> str:
        raise NotImplementedError

    def _encode_vector(self, vec: np.ndarray) -> Any:
        raise NotImplementedError

    def _insert_returning_id(self, cur: Any, sql: str, params: Sequence) -> int:
        raise NotImplementedError

    def dense_search(self, chunk_set_id: int, query: np.ndarray, k: int) -> list[tuple[str, float]]:
        raise NotImplementedError

    # -- plumbing ------------------------------------------------------
    def __init__(self) -> None:
        self.conn = self._connect()
        with self.transaction() as cur:
            for statement in self._schema().split(";"):
                if statement.strip():
                    cur.execute(statement)

    def close(self) -> None:
        self.conn.close()

    def _sql(self, sql: str) -> str:
        return sql if self.placeholder == "?" else sql.replace("?", self.placeholder)

    @contextmanager
    def transaction(self) -> Iterator[Any]:
        cur = self.conn.cursor()
        try:
            yield cur
            self.conn.commit()
        except BaseException:
            self.conn.rollback()
            raise
        finally:
            cur.close()

    def _query(self, sql: str, params: Sequence = ()) -> list[tuple]:
        cur = self.conn.cursor()
        try:
            cur.execute(self._sql(sql), tuple(params))
            rows = cur.fetchall()
        finally:
            cur.close()
        self.conn.commit()
        return rows

    @staticmethod
    def _json(value: Any) -> Any:
        return value if isinstance(value, (dict, list)) else json.loads(value)

    # -- corpus versions -----------------------------------------------
    def stage_version(self, label: str, snapshot: CorpusSnapshot) -> CorpusVersion:
        """Write a version's documents without making the version visible.

        Re-staging identical content is a no-op that returns the existing
        version; reusing a label for different content is an error.
        """
        if not snapshot.documents:
            raise EmptyCorpusError("refusing to stage an empty corpus")
        manifest = snapshot.manifest_hash
        existing = self._query(
            "SELECT id, label, manifest_hash, published FROM corpus_versions WHERE label = ? OR manifest_hash = ?",
            (label, manifest),
        )
        for row in existing:
            version = CorpusVersion(row[0], row[1], row[2], bool(row[3]))
            if version.manifest_hash == manifest:
                return version
            raise StoreError(f"label {label!r} already names a different corpus ({version.manifest_hash[:12]})")

        with self.transaction() as cur:
            version_id = self._insert_returning_id(
                cur,
                "INSERT INTO corpus_versions (label, manifest_hash, published, duplicates) VALUES (?, ?, ?, ?)",
                (label, manifest, False, json.dumps(snapshot.duplicates)),
            )
            cur.executemany(
                self._sql("INSERT INTO documents (version_id, doc_id, path, content_hash, text) VALUES (?, ?, ?, ?, ?)"),
                [(version_id, d.doc_id, d.path, d.content_hash, d.text) for d in snapshot.documents],
            )
        return CorpusVersion(version_id, label, manifest, False)

    def get_version(self, label: str, include_unpublished: bool = False) -> CorpusVersion:
        rows = self._query(
            "SELECT id, label, manifest_hash, published FROM corpus_versions WHERE label = ?", (label,)
        )
        if not rows or (not include_unpublished and not rows[0][3]):
            kind = "corpus version" if include_unpublished else "published corpus version"
            raise StoreError(f"no {kind} {label!r}")
        row = rows[0]
        return CorpusVersion(row[0], row[1], row[2], bool(row[3]))

    def list_versions(self, include_unpublished: bool = False) -> list[CorpusVersion]:
        rows = self._query("SELECT id, label, manifest_hash, published FROM corpus_versions ORDER BY id")
        versions = [CorpusVersion(r[0], r[1], r[2], bool(r[3])) for r in rows]
        return versions if include_unpublished else [v for v in versions if v.published]

    def documents(self, version_id: int) -> list[Document]:
        rows = self._query(
            "SELECT doc_id, path, text, content_hash FROM documents WHERE version_id = ? ORDER BY doc_id",
            (version_id,),
        )
        return [Document(r[0], r[1], r[2], r[3]) for r in rows]

    # -- chunk sets ----------------------------------------------------
    def _chunk_set_from_row(self, row: tuple) -> ChunkSet:
        return ChunkSet(row[0], row[1], row[2], self._json(row[3]), row[4], row[5], bool(row[6]))

    _CHUNK_SET_COLS = "id, version_id, chunker_name, params, embedder, content_hash, published"

    def stage_chunk_set(self, version_id: int, chunker_name: str, params: dict, chunks: list[Chunk]) -> ChunkSet:
        """Store chunks without embeddings; nothing becomes visible until publish_index.

        Chunking is deterministic, so asking again for a chunk set that
        already exists (staged or published) returns that set; publishing it
        with another embedder later creates a sibling.
        """
        params_hash = hash_obj(params)
        rows = self._query(
            f"SELECT {self._CHUNK_SET_COLS} FROM chunk_sets "
            "WHERE version_id = ? AND chunker_name = ? AND params_hash = ? ORDER BY published, id",
            (version_id, chunker_name, params_hash),
        )
        if rows:
            return self._chunk_set_from_row(rows[0])
        content_hash = chunk_set_content_hash(chunks)
        with self.transaction() as cur:
            chunk_set_id = self._insert_returning_id(
                cur,
                "INSERT INTO chunk_sets (version_id, chunker_name, params, params_hash, embedder, content_hash, published) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (version_id, chunker_name, json.dumps(params), params_hash, "", content_hash, False),
            )
            self._insert_chunks(cur, chunk_set_id, chunks, None)
        return ChunkSet(chunk_set_id, version_id, chunker_name, params, "", content_hash, False)

    def _insert_chunks(self, cur: Any, chunk_set_id: int, chunks: Sequence[Chunk | StoredChunk], embeddings: np.ndarray | None) -> None:
        if embeddings is not None and len(embeddings) != len(chunks):
            raise StoreError(f"{len(chunks)} chunks but {len(embeddings)} embeddings")
        sql = self._sql(
            "INSERT INTO chunks (chunk_set_id, chunk_id, doc_id, start_char, end_char, text_hash, text, embedding) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
        )
        for i, c in enumerate(chunks):
            vec = None if embeddings is None else self._encode_vector(embeddings[i])
            text_hash = c.text_hash if isinstance(c, Chunk) else Chunk(c.chunk_id, c.doc_id, c.start, c.end, c.text).text_hash
            cur.execute(sql, (chunk_set_id, c.chunk_id, c.doc_id, c.start, c.end, text_hash, c.text, vec))

    def publish_index(self, chunk_set_id: int, embedder: str = "", embeddings: np.ndarray | None = None) -> ChunkSet:
        """Atomically attach embeddings to a staged chunk set and publish it and its version.

        Publishing an already-published chunk set with a different embedder
        creates a sibling chunk set (same chunks, new embeddings), so vectors
        from two models are never mixed in one set.
        """
        cs = self.get_chunk_set(chunk_set_id)
        if bool(embedder) != (embeddings is not None):
            raise StoreError("pass both embedder and embeddings, or neither")
        chunks = self.chunks(chunk_set_id)
        with self.transaction() as cur:
            if cs.published:
                if cs.embedder == embedder:
                    return cs
                target = self._insert_returning_id(
                    cur,
                    "INSERT INTO chunk_sets (version_id, chunker_name, params, params_hash, embedder, content_hash, published) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (cs.version_id, cs.chunker_name, json.dumps(cs.params), hash_obj(cs.params), embedder, cs.content_hash, True),
                )
                self._insert_chunks(cur, target, chunks, embeddings)
            else:
                target = chunk_set_id
                if embeddings is not None:
                    if len(embeddings) != len(chunks):
                        raise StoreError(f"{len(chunks)} chunks but {len(embeddings)} embeddings")
                    sql = self._sql("UPDATE chunks SET embedding = ? WHERE chunk_set_id = ? AND chunk_id = ?")
                    for c, vec in zip(chunks, embeddings):
                        cur.execute(sql, (self._encode_vector(vec), chunk_set_id, c.chunk_id))
                cur.execute(
                    self._sql("UPDATE chunk_sets SET embedder = ?, published = ? WHERE id = ?"),
                    (embedder, True, chunk_set_id),
                )
            cur.execute(self._sql("UPDATE corpus_versions SET published = ? WHERE id = ?"), (True, cs.version_id))
        return self.get_chunk_set(target)

    def get_chunk_set(self, chunk_set_id: int) -> ChunkSet:
        rows = self._query(f"SELECT {self._CHUNK_SET_COLS} FROM chunk_sets WHERE id = ?", (chunk_set_id,))
        if not rows:
            raise StoreError(f"no chunk set {chunk_set_id}")
        return self._chunk_set_from_row(rows[0])

    def find_chunk_set(self, version_id: int, chunker_name: str, params: dict, embedder: str | None) -> ChunkSet:
        """A published chunk set; ``embedder=None`` accepts any (BM25 needs no vectors)."""
        rows = self._query(
            f"SELECT {self._CHUNK_SET_COLS} FROM chunk_sets "
            "WHERE version_id = ? AND chunker_name = ? AND params_hash = ? AND published = ? ORDER BY id",
            (version_id, chunker_name, hash_obj(params), True),
        )
        sets = [self._chunk_set_from_row(r) for r in rows]
        if embedder is not None:
            sets = [s for s in sets if s.embedder == embedder]
        if not sets:
            want = f" with embedder {embedder!r}" if embedder else ""
            raise StoreError(f"no published chunk set {chunker_name} {params}{want} for version {version_id}; run `ragl index`")
        return sets[0]

    def list_chunk_sets(self, version_id: int | None = None) -> list[ChunkSet]:
        sql = f"SELECT {self._CHUNK_SET_COLS} FROM chunk_sets"
        params: tuple = ()
        if version_id is not None:
            sql += " WHERE version_id = ?"
            params = (version_id,)
        return [self._chunk_set_from_row(r) for r in self._query(sql + " ORDER BY id", params)]

    def chunks(self, chunk_set_id: int) -> list[StoredChunk]:
        rows = self._query(
            "SELECT chunk_id, doc_id, start_char, end_char, text FROM chunks WHERE chunk_set_id = ? "
            "ORDER BY doc_id, start_char, chunk_id",
            (chunk_set_id,),
        )
        return [StoredChunk(*r) for r in rows]

    # -- runs ----------------------------------------------------------
    def save_run(self, run: dict, results: list[dict]) -> int:
        with self.transaction() as cur:
            run_id = self._insert_returning_id(
                cur,
                "INSERT INTO runs (name, config_hash, config, corpus_version, chunk_set, retriever, k, metrics, "
                "result_hash, environment, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run["name"], run["config_hash"], json.dumps(run["config"]), run["corpus_version"],
                    run["chunk_set"], run["retriever"], run["k"], json.dumps(run["metrics"]),
                    run["result_hash"], json.dumps(run["environment"]), run["created_at"],
                ),
            )
            cur.executemany(
                self._sql(
                    "INSERT INTO run_results (run_id, question_id, split, status, ranked_chunk_ids, gold_hit_rank, "
                    "scores, detail, latency_ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
                ),
                [
                    (
                        run_id, r["question_id"], r["split"], r["status"], json.dumps(r["ranked_chunk_ids"]),
                        r["gold_hit_rank"], json.dumps(r["scores"]), json.dumps(r["detail"]), r["latency_ms"],
                    )
                    for r in results
                ],
            )
        return run_id

    _RUN_COLS = "id, name, config_hash, config, corpus_version, chunk_set, retriever, k, metrics, result_hash, environment, created_at"

    def _run_from_row(self, r: tuple) -> dict:
        return {
            "id": r[0], "name": r[1], "config_hash": r[2], "config": self._json(r[3]), "corpus_version": r[4],
            "chunk_set": r[5], "retriever": r[6], "k": r[7], "metrics": self._json(r[8]), "result_hash": r[9],
            "environment": self._json(r[10]), "created_at": r[11],
        }

    def get_run(self, ref: str | int) -> dict:
        """A run by numeric id, or the latest run with that name."""
        ref = str(ref)
        if ref.isdigit():
            rows = self._query(f"SELECT {self._RUN_COLS} FROM runs WHERE id = ?", (int(ref),))
        else:
            rows = self._query(f"SELECT {self._RUN_COLS} FROM runs WHERE name = ? ORDER BY id DESC", (ref,))
        if not rows:
            raise StoreError(f"no run {ref!r}")
        return self._run_from_row(rows[0])

    def list_runs(self) -> list[dict]:
        return [self._run_from_row(r) for r in self._query(f"SELECT {self._RUN_COLS} FROM runs ORDER BY id")]

    def run_results(self, run_id: int) -> list[dict]:
        rows = self._query(
            "SELECT question_id, split, status, ranked_chunk_ids, gold_hit_rank, scores, detail, latency_ms "
            "FROM run_results WHERE run_id = ? ORDER BY question_id",
            (run_id,),
        )
        return [
            {
                "question_id": r[0], "split": r[1], "status": r[2], "ranked_chunk_ids": self._json(r[3]),
                "gold_hit_rank": r[4], "scores": self._json(r[5]), "detail": self._json(r[6]), "latency_ms": r[7],
            }
            for r in rows
        ]

    # -- judge ---------------------------------------------------------
    def judge_cache_get(self, key: str) -> tuple[str, str] | None:
        rows = self._query("SELECT verdict, raw FROM judge_cache WHERE key = ?", (key,))
        return (rows[0][0], rows[0][1]) if rows else None

    def judge_cache_put(self, key: str, model: str, prompt_hash: str, verdict: str, raw: str) -> None:
        with self.transaction() as cur:
            cur.execute(
                self._sql(
                    "INSERT INTO judge_cache (key, model, prompt_hash, verdict, raw) VALUES (?, ?, ?, ?, ?) "
                    "ON CONFLICT (key) DO NOTHING"
                ),
                (key, model, prompt_hash, verdict, raw),
            )

    def save_judgment(self, judge_run_id: str, pair_id: str, question_id: str, answer_a: str, answer_b: str, order: str, verdict: str) -> None:
        with self.transaction() as cur:
            cur.execute(
                self._sql(
                    "INSERT INTO judgments (judge_run_id, pair_id, question_id, answer_a, answer_b, position_order, verdict) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT (judge_run_id, pair_id, position_order) DO NOTHING"
                ),
                (judge_run_id, pair_id, question_id, answer_a, answer_b, order, verdict),
            )


class SQLiteStore(Store):
    def __init__(self, path: str | Path = ".ragl/ragl.db"):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        super().__init__()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL") if self.path != ":memory:" else None
        return conn

    def _schema(self) -> str:
        return SCHEMA.format(serial="INTEGER PRIMARY KEY AUTOINCREMENT", json="TEXT", vector="BLOB")

    def _encode_vector(self, vec: np.ndarray) -> bytes:
        return np.asarray(vec, dtype=np.float32).tobytes()

    def _insert_returning_id(self, cur: sqlite3.Cursor, sql: str, params: Sequence) -> int:
        cur.execute(sql, tuple(params))
        return int(cur.lastrowid)

    def dense_search(self, chunk_set_id: int, query: np.ndarray, k: int) -> list[tuple[str, float]]:
        rows = self._query(
            "SELECT chunk_id, embedding FROM chunks WHERE chunk_set_id = ? AND embedding IS NOT NULL",
            (chunk_set_id,),
        )
        if not rows:
            raise StoreError(f"chunk set {chunk_set_id} has no embeddings")
        ids = [r[0] for r in rows]
        matrix = np.vstack([np.frombuffer(r[1], dtype=np.float32) for r in rows])
        q = np.asarray(query, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1) * (np.linalg.norm(q) or 1.0)
        sims = (matrix @ q) / np.where(norms == 0, 1.0, norms)
        order = sorted(range(len(ids)), key=lambda i: (-round(float(sims[i]), 6), ids[i]))[:k]
        return [(ids[i], float(sims[i])) for i in order]


class PostgresStore(Store):
    placeholder = "%s"

    def __init__(self, dsn: str):
        self.dsn = dsn
        super().__init__()

    def _connect(self) -> Any:
        import psycopg
        from pgvector.psycopg import register_vector

        conn = psycopg.connect(self.dsn)
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.commit()
        register_vector(conn)
        return conn

    def _schema(self) -> str:
        return SCHEMA.format(serial="SERIAL PRIMARY KEY", json="JSONB", vector="vector")

    def _encode_vector(self, vec: np.ndarray) -> Any:
        return np.asarray(vec, dtype=np.float32)

    def _insert_returning_id(self, cur: Any, sql: str, params: Sequence) -> int:
        cur.execute(self._sql(sql) + " RETURNING id", tuple(params))
        return int(cur.fetchone()[0])

    def dense_search(self, chunk_set_id: int, query: np.ndarray, k: int) -> list[tuple[str, float]]:
        # Exact scan, ordered by rounded distance then chunk_id: ties break the same way every run.
        rows = self._query(
            "SELECT chunk_id, 1 - (embedding <=> %s) AS sim FROM chunks "
            "WHERE chunk_set_id = %s AND embedding IS NOT NULL "
            "ORDER BY round((embedding <=> %s)::numeric, 6), chunk_id LIMIT %s",
            (self._encode_vector(query), chunk_set_id, self._encode_vector(query), k),
        )
        if not rows and not self._query("SELECT 1 FROM chunks WHERE chunk_set_id = %s AND embedding IS NOT NULL LIMIT 1", (chunk_set_id,)):
            raise StoreError(f"chunk set {chunk_set_id} has no embeddings")
        return [(r[0], float(r[1])) for r in rows]


def open_store(url: str | None = None) -> Store:
    """``RAGL_DATABASE_URL`` (or ``url``) selects the backend.

    ``postgresql://...`` opens PostgreSQL; ``sqlite:///path`` or a bare path
    opens SQLite; nothing set means ``.ragl/ragl.db``.
    """
    url = url or os.environ.get("RAGL_DATABASE_URL") or ".ragl/ragl.db"
    if url.startswith(("postgresql://", "postgres://")):
        return PostgresStore(url)
    if url.startswith("sqlite:///"):
        url = url[len("sqlite:///"):]
    return SQLiteStore(url)
