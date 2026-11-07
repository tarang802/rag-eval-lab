"""Shared contract every retriever adapter must satisfy."""

import pytest

from helpers import write_corpus
from ragl.chunking import FixedSizeChunker, chunk_documents
from ragl.corpus import load_directory
from ragl.embed import HashingEmbedder
from ragl.retrievers import BM25Retriever, DenseRetriever, HybridRetriever

FILES = {
    "leave.md": "Annual leave is 25 days. Sick leave is ten days. Parental leave is sixteen weeks.",
    "expenses.md": "Submit expense claims within 30 days. Receipts are required above 25 euros.",
    "security.md": "Laptops must use full disk encryption. Report phishing to the security team.",
}


@pytest.fixture
def indexed(store, tmp_path):
    snap = load_directory(write_corpus(tmp_path / "c", FILES))
    version = store.stage_version("v1", snap)
    chunker = FixedSizeChunker(40, 0)
    cs = store.stage_chunk_set(version.id, chunker.name, chunker.params, chunk_documents(chunker, snap.documents))
    embedder = HashingEmbedder(128)
    chunks = store.chunks(cs.id)
    cs = store.publish_index(cs.id, embedder.name, embedder.embed_documents([c.text for c in chunks]))
    return store, cs, embedder


def all_retrievers(store, cs, embedder):
    bm25 = BM25Retriever(store.chunks(cs.id))
    dense = DenseRetriever(store, cs.id, embedder)
    return [bm25, dense, HybridRetriever([bm25, dense])]


def test_contract_shape_order_and_determinism(indexed):
    store, cs, embedder = indexed
    known = {c.chunk_id: c for c in store.chunks(cs.id)}
    for r in all_retrievers(store, cs, embedder):
        refs = r.retrieve("how many days of annual leave", 3)
        assert 0 < len(refs) <= 3, r.name
        assert len({x.chunk_id for x in refs}) == len(refs), r.name
        scores = [x.score for x in refs]
        assert scores == sorted(scores, reverse=True), r.name
        for x in refs:
            c = known[x.chunk_id]
            assert (x.doc_id, x.start, x.end) == (c.doc_id, c.start, c.end), r.name
        assert r.retrieve("how many days of annual leave", 3) == refs, r.name
        assert r.name


def test_keyword_query_finds_its_document(indexed):
    store, cs, embedder = indexed
    for r in all_retrievers(store, cs, embedder):
        assert r.retrieve("disk encryption laptops", 1)[0].doc_id == "security.md", r.name


def test_dense_refuses_a_different_embedder(indexed):
    store, cs, _ = indexed
    with pytest.raises(ValueError, match="re-index"):
        DenseRetriever(store, cs.id, HashingEmbedder(64))


def test_rrf_fusion_fixture():
    class Fixed:
        def __init__(self, name, ids):
            self._name, self.ids = name, ids

        @property
        def name(self):
            return self._name

        def retrieve(self, query, k):
            from ragl.retrievers import ChunkRef
            return [ChunkRef(i, "d", 0, 1, 1.0 / (n + 1)) for n, i in enumerate(self.ids[:k])]

    # x: ranks 1 and 3 -> 1/61 + 1/63; y: ranks 2 and 1 -> 1/62 + 1/61; z: rank 3 only -> 1/63
    hybrid = HybridRetriever([Fixed("a", ["x", "y", "z"]), Fixed("b", ["y", "w", "x"])], rrf_k=60, depth=3)
    refs = hybrid.retrieve("q", 4)
    assert [r.chunk_id for r in refs] == ["y", "x", "w", "z"]
    assert refs[0].score == pytest.approx(1 / 62 + 1 / 61)
    assert refs[1].score == pytest.approx(1 / 61 + 1 / 63)
