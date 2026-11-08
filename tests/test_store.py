import numpy as np
import pytest

from helpers import write_corpus
from ragl.chunking import FixedSizeChunker, chunk_documents
from ragl.corpus import load_directory
from ragl.store import StoreError


def staged(store, tmp_path, label="v1", files=None):
    snap = load_directory(write_corpus(tmp_path / label, files or {"a.md": "alpha beta gamma " * 20, "b.md": "delta " * 30}))
    version = store.stage_version(label, snap)
    chunker = FixedSizeChunker(60, 10)
    chunks = chunk_documents(chunker, snap.documents)
    cs = store.stage_chunk_set(version.id, chunker.name, chunker.params, chunks)
    return version, cs, chunks


def test_staged_version_is_invisible_until_published(store, tmp_path):
    version, cs, chunks = staged(store, tmp_path)
    assert store.list_versions() == []
    with pytest.raises(StoreError):
        store.get_version("v1")

    published = store.publish_index(cs.id, "test-embedder", np.ones((len(chunks), 4)))
    assert published.published and published.embedder == "test-embedder"
    assert [v.label for v in store.list_versions()] == ["v1"]
    assert store.get_version("v1").published


def test_interrupted_index_build_leaves_nothing_visible(store, tmp_path):
    version, cs, chunks = staged(store, tmp_path)
    too_few = np.ones((len(chunks) - 1, 4))  # the build died before embedding the last chunk
    with pytest.raises(StoreError):
        store.publish_index(cs.id, "test-embedder", too_few)
    assert store.list_versions() == []
    assert not store.get_chunk_set(cs.id).published


def test_failure_inside_publish_transaction_rolls_back(store, tmp_path, monkeypatch):
    version, cs, chunks = staged(store, tmp_path)
    calls = {"n": 0}
    real = store._encode_vector

    def flaky(vec):
        calls["n"] += 1
        if calls["n"] == len(chunks) // 2:
            raise RuntimeError("embedding worker crashed")
        return real(vec)

    monkeypatch.setattr(store, "_encode_vector", flaky)
    with pytest.raises(RuntimeError):
        store.publish_index(cs.id, "test-embedder", np.ones((len(chunks), 4)))
    monkeypatch.undo()

    assert store.list_versions() == []
    cs_after = store.get_chunk_set(cs.id)
    assert not cs_after.published and cs_after.embedder == ""
    # A clean retry succeeds.
    assert store.publish_index(cs.id, "test-embedder", np.ones((len(chunks), 4))).published


def test_restaging_same_content_is_idempotent_and_label_conflicts_fail(store, tmp_path):
    files = {"a.md": "one two three"}
    first = store.stage_version("v1", load_directory(write_corpus(tmp_path / "x", files)))
    again = store.stage_version("v1-copy", load_directory(write_corpus(tmp_path / "y", files)))
    assert again.id == first.id
    with pytest.raises(StoreError):
        store.stage_version("v1", load_directory(write_corpus(tmp_path / "z", {"a.md": "changed"})))


def test_embedding_swap_creates_a_separate_chunk_set(store, tmp_path):
    version, cs, chunks = staged(store, tmp_path)
    a = store.publish_index(cs.id, "model-a", np.ones((len(chunks), 4)))
    b = store.publish_index(cs.id, "model-b", np.ones((len(chunks), 8)))
    assert a.id != b.id and a.content_hash == b.content_hash
    assert store.find_chunk_set(version.id, cs.chunker_name, cs.params, "model-b").id == b.id
    assert store.find_chunk_set(version.id, cs.chunker_name, cs.params, "model-a").id == a.id
    with pytest.raises(StoreError):
        store.find_chunk_set(version.id, cs.chunker_name, cs.params, "model-c")


def test_rechunking_a_published_version_reuses_the_chunk_set(store, tmp_path):
    version, cs, chunks = staged(store, tmp_path)
    published = store.publish_index(cs.id)
    again = store.stage_chunk_set(version.id, cs.chunker_name, cs.params, chunks)
    assert again.id == published.id and again.published
    assert store.publish_index(again.id).id == published.id  # same (empty) embedder: no-op


def test_dense_search_orders_by_cosine_then_chunk_id(store, tmp_path):
    version, cs, chunks = staged(store, tmp_path)
    vecs = np.zeros((len(chunks), 3))
    vecs[:, 0] = 1.0
    vecs[2] = [0.0, 1.0, 0.0]
    store.publish_index(cs.id, "m", vecs)
    hits = store.dense_search(cs.id, np.array([0.0, 1.0, 0.0]), 3)
    assert hits[0][0] == chunks[2].chunk_id
    tied = [h[0] for h in hits[1:]]
    assert tied == sorted(tied)
