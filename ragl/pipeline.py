"""ingest -> chunk -> index, the steps behind ``ragl ingest/chunk/index``."""

from __future__ import annotations

from pathlib import Path

import yaml

from ragl.chunking import build_chunker, chunk_documents
from ragl.corpus import load_directory
from ragl.embed import build_embedder
from ragl.store import ChunkSet, CorpusVersion, Store


def ingest(store: Store, directory: str | Path, label: str) -> tuple[CorpusVersion, list[tuple[str, str]]]:
    """Stage a directory as a corpus version. Returns the version and skipped duplicates."""
    snapshot = load_directory(directory)
    return store.stage_version(label, snapshot), snapshot.duplicates


def chunk(store: Store, label: str, chunker_name: str, params: dict) -> ChunkSet:
    version = store.get_version(label, include_unpublished=True)
    chunker = build_chunker(chunker_name, **params)
    chunks = chunk_documents(chunker, store.documents(version.id))
    return store.stage_chunk_set(version.id, chunker.name, chunker.params, chunks)


def index(store: Store, chunk_set_id: int, embedder_spec: str | dict | None = None) -> ChunkSet:
    """Embed a chunk set (or not, for keyword-only use) and publish it in one transaction."""
    if not embedder_spec or embedder_spec == "none":
        return store.publish_index(chunk_set_id)
    if isinstance(embedder_spec, str) and embedder_spec.lstrip().startswith("{"):
        embedder_spec = yaml.safe_load(embedder_spec)  # inline YAML: {type: ollama, model: ..., query_prefix: ...}
    embedder = build_embedder(embedder_spec)
    chunks = store.chunks(chunk_set_id)
    # Embeddings are computed before the publishing transaction opens: a crash
    # here leaves the staged chunk set unpublished and the version invisible.
    vectors = embedder.embed_documents([c.text for c in chunks])
    return store.publish_index(chunk_set_id, embedder.name, vectors)


def build(store: Store, directory: str | Path, label: str, chunker_name: str, params: dict, embedder_spec: str | dict | None = None) -> ChunkSet:
    """All three steps, for scripts and tests."""
    ingest(store, directory, label)
    cs = chunk(store, label, chunker_name, params)
    return index(store, cs.id, embedder_spec)
