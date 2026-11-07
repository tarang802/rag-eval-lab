"""Retrievers behind one interface: ``retrieve(query, k) -> list[ChunkRef]``.

A ``ChunkRef`` carries the document and character span of what was
retrieved. Relevance is judged on that span, never on the chunk id, so a
retriever with its own chunking (an external service) is scored the same
way as the built-in ones.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol, Sequence

from rank_bm25 import BM25Okapi

from ragl.embed import Embedder
from ragl.store import Store, StoredChunk


@dataclass(frozen=True)
class ChunkRef:
    chunk_id: str
    doc_id: str
    start: int
    end: int
    score: float


class Retriever(Protocol):
    @property
    def name(self) -> str: ...

    def retrieve(self, query: str, k: int) -> list[ChunkRef]: ...


_TOKEN = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def _ranked(scored: Sequence[tuple[StoredChunk, float]], k: int) -> list[ChunkRef]:
    # Scores are rounded before sorting so float noise cannot reorder ties; ties break on chunk_id.
    order = sorted(scored, key=lambda cs: (-round(cs[1], 9), cs[0].chunk_id))[:k]
    return [ChunkRef(c.chunk_id, c.doc_id, c.start, c.end, float(s)) for c, s in order]


class BM25Retriever:
    """Okapi BM25 (``rank_bm25``) over a chunk set, lowercase word tokens, no stemming."""

    def __init__(self, chunks: list[StoredChunk], k1: float = 1.5, b: float = 0.75):
        if not chunks:
            raise ValueError("BM25 needs at least one chunk")
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.index = BM25Okapi([tokenize(c.text) for c in chunks], k1=k1, b=b)

    @property
    def name(self) -> str:
        return f"bm25(k1={self.k1},b={self.b})"

    def retrieve(self, query: str, k: int) -> list[ChunkRef]:
        scores = self.index.get_scores(tokenize(query))
        return _ranked(list(zip(self.chunks, scores)), k)


class DenseRetriever:
    """Exact cosine search over a chunk set's stored embeddings."""

    def __init__(self, store: Store, chunk_set_id: int, embedder: Embedder):
        cs = store.get_chunk_set(chunk_set_id)
        if cs.embedder != embedder.name:
            raise ValueError(
                f"chunk set {chunk_set_id} was indexed with {cs.embedder!r}, but queries would use "
                f"{embedder.name!r}; re-index with the new embedder instead of mixing vector spaces"
            )
        self.store = store
        self.chunk_set_id = chunk_set_id
        self.embedder = embedder
        self.by_id = {c.chunk_id: c for c in store.chunks(chunk_set_id)}

    @property
    def name(self) -> str:
        return f"dense({self.embedder.name})"

    def retrieve(self, query: str, k: int) -> list[ChunkRef]:
        hits = self.store.dense_search(self.chunk_set_id, self.embedder.embed_query(query), k)
        return [ChunkRef(cid, self.by_id[cid].doc_id, self.by_id[cid].start, self.by_id[cid].end, s) for cid, s in hits]


class HybridRetriever:
    """Reciprocal rank fusion: score(d) = sum over members of 1 / (rrf_k + rank_m(d)).

    Each member contributes its top ``depth`` results (ranks start at 1).
    Members must share a chunk set, since fusion matches on chunk_id.
    """

    def __init__(self, members: list[Retriever], rrf_k: int = 60, depth: int = 50):
        if len(members) < 2:
            raise ValueError("hybrid retrieval needs at least two members")
        self.members = members
        self.rrf_k = rrf_k
        self.depth = depth

    @property
    def name(self) -> str:
        return f"hybrid(rrf_k={self.rrf_k},depth={self.depth};{'+'.join(m.name for m in self.members)})"

    def retrieve(self, query: str, k: int) -> list[ChunkRef]:
        fused: dict[str, float] = {}
        refs: dict[str, ChunkRef] = {}
        for member in self.members:
            for rank, ref in enumerate(member.retrieve(query, max(k, self.depth)), start=1):
                fused[ref.chunk_id] = fused.get(ref.chunk_id, 0.0) + 1.0 / (self.rrf_k + rank)
                refs.setdefault(ref.chunk_id, ref)
        order = sorted(fused, key=lambda cid: (-round(fused[cid], 12), cid))[:k]
        return [ChunkRef(cid, refs[cid].doc_id, refs[cid].start, refs[cid].end, fused[cid]) for cid in order]
