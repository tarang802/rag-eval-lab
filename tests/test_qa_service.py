"""The QA-service adapter against a fake service with its own chunking."""

import json
import textwrap
from urllib.parse import quote

import httpx
import pytest

from helpers import write_corpus
from ragl import pipeline
from ragl.adapters.qa_service import AdapterError, QAServiceRetriever, check_citations
from ragl.gold import ResolvedSpan
from ragl.retrievers import ChunkRef
from ragl.runner import execute, load_config

DOCS = {
    "leave-policy.md": "Annual leave is 25 days per year. Sick leave is paid for 20 days.",
    "security.md": "Passwords must be at least 14 characters long. Report phishing to security.",
}


def fake_service(chunks_for_query, answer="25 days", sources=("leave-policy.pdf p.1",)):
    """A service that chunks by sentence, labels sources like the real app, and cites in X-Sources."""
    calls = {"retrieve": 0, "ask": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if request.url.path == "/retrieve":
            calls["retrieve"] += 1
            return httpx.Response(200, json={"chunks": chunks_for_query(body["query"])[: body["k"]]})
        if request.url.path == "/ask":
            calls["ask"] += 1
            return httpx.Response(200, text=answer, headers={"X-Sources": quote(json.dumps(list(sources)))})
        return httpx.Response(404)

    return httpx.Client(transport=httpx.MockTransport(handler), base_url="http://qa"), calls


def sentence_chunks(query):
    return [
        {"id": "c7", "source": "leave-policy.pdf p.1", "text": "Annual leave is 25 days per year."},
        {"id": "c2", "source": "security.pdf p.1", "text": "Passwords must be at least 14 characters long."},
        {"id": "c9", "source": "leave-policy.pdf p.1", "text": "text the PDF extractor mangled"},
    ]


def test_service_chunks_map_back_to_corpus_spans():
    client, _ = fake_service(sentence_chunks)
    r = QAServiceRetriever("http://qa", client=client)
    r.bind_corpus(DOCS)
    refs = r.retrieve("annual leave", 3)
    assert [x.chunk_id for x in refs] == ["svc:c7", "svc:c2", "svc:c9"]
    assert (refs[0].doc_id, DOCS["leave-policy.md"][refs[0].start:refs[0].end]) == ("leave-policy.md", "Annual leave is 25 days per year.")
    assert refs[1].doc_id == "security.md"
    assert (refs[2].start, refs[2].end) == (-1, -1)  # unplaceable text keeps its rank but is never relevant


def test_unmappable_source_and_unbound_corpus_fail_loudly():
    client, _ = fake_service(lambda q: [{"id": "x", "source": "mystery.pdf p.2", "text": "hi"}])
    r = QAServiceRetriever("http://qa", client=client)
    with pytest.raises(AdapterError, match="bind_corpus"):
        r.retrieve("q", 1)
    r.bind_corpus(DOCS)
    with pytest.raises(AdapterError, match="source_map"):
        r.retrieve("q", 1)
    r.source_map = {"mystery.pdf": "security.md"}
    assert r.retrieve("q", 1)[0].doc_id == "security.md"


def test_citation_check():
    gold = [ResolvedSpan("a.md", 0, 20, 1, "exact", 1.0)]
    retrieved = [ChunkRef("x", "a.md", 0, 30, 1.0), ChunkRef("y", "a.md", 40, 80, 0.5)]
    assert check_citations(["x"], retrieved, gold).as_dict() == {"cited": 1, "among_retrieved": True, "supports_gold": True, "detail": "ok"}
    c = check_citations(["y", "unretrieved:z.pdf"], retrieved, gold)
    assert not c.among_retrieved and not c.supports_gold
    assert check_citations([], retrieved, gold).detail == "no citations"


def test_eval_run_through_the_service(store, tmp_path, monkeypatch):
    pipeline.ingest(store, write_corpus(tmp_path / "c", DOCS), "v1")
    # The version must be published to be evaluated; a keyword-only chunk set does that.
    cs = pipeline.chunk(store, "v1", "fixed", {"size": 200, "overlap": 0})
    pipeline.index(store, cs.id)
    (tmp_path / "gold.yaml").write_text(textwrap.dedent("""
        - {id: leave, question: 'How much annual leave?', doc: leave-policy.md, quote: Annual leave is 25 days per year., answers: [25 days]}
        - {id: pw, question: 'How long must passwords be?', doc: security.md, quote: Passwords must be at least 14 characters long., answers: [14 characters]}
    """), encoding="utf-8")
    client, calls = fake_service(sentence_chunks)
    monkeypatch.setattr(QAServiceRetriever, "from_spec", classmethod(lambda cls, spec: cls(spec["url"], client=client)))
    cfg = {"name": "svc", "corpus": "v1", "retriever": {"type": "http", "url": "http://qa"}, "gold": "gold.yaml",
           "k": 2, "bootstrap_resamples": 200, "generator": "retriever"}
    out = execute(store, load_config(cfg, base_dir=tmp_path))
    by_id = {r["question_id"]: r for r in out.results}
    assert by_id["leave"]["gold_hit_rank"] == 1 and by_id["pw"]["gold_hit_rank"] == 2
    assert by_id["leave"]["detail"]["citation_check"]["supports_gold"] is True
    # The service always cites the leave policy, so the password answer cites the wrong chunk.
    assert by_id["pw"]["detail"]["citation_check"]["supports_gold"] is False
    assert by_id["pw"]["detail"]["attribution"] == "generation"  # evidence retrieved, answer wrong
    assert out.run["metrics"]["citations"] == {"checked": 2, "all_among_retrieved": 2, "supports_gold": 1}
    assert out.run["chunk_set"] == 0 and calls == {"retrieve": 2, "ask": 2}
