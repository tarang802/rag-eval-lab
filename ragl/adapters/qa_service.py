"""Adapter for an HTTP question-answering service (the Local-First Document QA app).

The service chunks documents its own way, so its chunk ids mean nothing to
the lab. The adapter maps every returned chunk back to a document and a
character span in the corpus version under test, and relevance is then
judged on spans like for any built-in retriever.

Endpoints the adapter expects (see docs/qa-service.md):

* ``POST {url}/retrieve`` with ``{"query": str, "k": int}`` returning
  ``{"chunks": [{"id": str, "source": str, "text": str}, ...]}`` in rank
  order. ``doc_id``/``start``/``end`` may be returned instead of ``text``.
* ``POST {url}/ask`` with ``{"query": str}`` returning the answer as the body
  and the cited sources as a URL-encoded JSON list in the ``X-Sources``
  header (what the service already does).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any
from urllib.parse import unquote

import httpx

from ragl.gold import GoldSpan, Question, ResolvedSpan, locate
from ragl.metrics import DEFAULT_RELEVANCE_THRESHOLD, coverage
from ragl.retrievers import ChunkRef


class AdapterError(RuntimeError):
    pass


class QAServiceRetriever:
    def __init__(
        self,
        url: str,
        source_map: dict[str, str] | None = None,
        timeout: float = 120.0,
        client: httpx.Client | None = None,
    ):
        self.url = url.rstrip("/")
        self.source_map = source_map or {}
        self.client = client or httpx.Client(timeout=timeout)
        self.docs: dict[str, str] = {}
        self.last_citations: list[str] = []
        self._last_query: str | None = None
        self._last_refs: list[ChunkRef] = []
        self._last_labels: dict[str, str] = {}

    @classmethod
    def from_spec(cls, spec: dict) -> QAServiceRetriever:
        return cls(spec["url"], spec.get("source_map"), spec.get("timeout", 120.0))

    @property
    def name(self) -> str:
        return f"http({self.url})"

    def bind_corpus(self, docs: dict[str, str]) -> None:
        """The corpus version the service was loaded with; needed to map chunks to spans."""
        self.docs = docs

    def _doc_for_source(self, source: str) -> str:
        """Service source labels look like ``leave-policy.pdf p.3``; map them to a doc_id."""
        name = source.rsplit(" p.", 1)[0]
        if name in self.source_map:
            return self.source_map[name]
        if name in self.docs:
            return name
        stem = PurePosixPath(name).stem
        matches = [d for d in self.docs if PurePosixPath(d).stem == stem]
        if len(matches) == 1:
            return matches[0]
        raise AdapterError(f"cannot map service source {source!r} to a corpus document; add it to source_map")

    def _to_ref(self, raw: dict, rank: int) -> ChunkRef:
        chunk_id = f"svc:{raw.get('id', rank)}"
        score = float(raw.get("score", 1.0 / rank))
        if {"doc_id", "start", "end"} <= raw.keys():
            return ChunkRef(chunk_id, raw["doc_id"], int(raw["start"]), int(raw["end"]), score)
        doc_id = self._doc_for_source(str(raw["source"]))
        found = locate(self.docs[doc_id], GoldSpan(doc_id, str(raw["text"]).strip()))
        if found is None:
            # Text the lab cannot place (e.g. PDF extraction differs from the corpus text).
            # It still occupies a rank, but can never be judged relevant.
            return ChunkRef(chunk_id, doc_id, -1, -1, score)
        return ChunkRef(chunk_id, doc_id, found[0], found[1], score)

    def retrieve(self, query: str, k: int) -> list[ChunkRef]:
        if not self.docs:
            raise AdapterError("call bind_corpus() with the corpus version under test first")
        resp = self.client.post(f"{self.url}/retrieve", json={"query": query, "k": k})
        resp.raise_for_status()
        raw_chunks = resp.json().get("chunks", [])[:k]
        refs = [self._to_ref(raw, rank) for rank, raw in enumerate(raw_chunks, start=1)]
        self._last_query, self._last_refs = query, refs
        self._last_labels = {ref.chunk_id: str(raw.get("source", ref.doc_id)) for ref, raw in zip(refs, raw_chunks)}
        self.last_citations = []
        return refs

    def answer(self, question: Question, retrieved: list[ChunkRef]) -> str:
        """Ask the service; records which retrieved chunks its cited sources point at."""
        resp = self.client.post(f"{self.url}/ask", json={"query": question.question})
        resp.raise_for_status()
        sources = json.loads(unquote(resp.headers.get("X-Sources", "%5B%5D")))
        self.last_citations = cited_chunk_ids(sources, retrieved, self._last_labels)
        return resp.text


def cited_chunk_ids(sources: list[str], retrieved: list[ChunkRef], labels: dict[str, str]) -> list[str]:
    """Retrieved chunk ids whose source label matches a cited source; unmatched citations keep a marker."""
    out: list[str] = []
    for source in sources:
        hits = [r.chunk_id for r in retrieved if labels.get(r.chunk_id) == source]
        out.extend(hits or [f"unretrieved:{source}"])
    return out


@dataclass(frozen=True)
class CitationCheck:
    cited: int
    among_retrieved: bool  # every citation points at a retrieved chunk
    supports_gold: bool  # at least one cited chunk contains the gold span
    detail: str

    def as_dict(self) -> dict[str, Any]:
        return {"cited": self.cited, "among_retrieved": self.among_retrieved, "supports_gold": self.supports_gold, "detail": self.detail}


def check_citations(
    citations: list[str],
    retrieved: list[ChunkRef],
    gold: list[ResolvedSpan],
    threshold: float = DEFAULT_RELEVANCE_THRESHOLD,
) -> CitationCheck:
    """Mechanical citation check: cited chunks are among those retrieved and contain the supporting span."""
    by_id = {r.chunk_id: r for r in retrieved}
    if not citations:
        return CitationCheck(0, False, False, "no citations")
    missing = [c for c in citations if c not in by_id]
    supporting = [c for c in citations if c in by_id and any(coverage(by_id[c], g) >= threshold for g in gold)]
    parts = []
    if missing:
        parts.append(f"{len(missing)} citation(s) not among retrieved chunks")
    if not supporting:
        parts.append("no cited chunk contains the gold span")
    return CitationCheck(len(citations), not missing, bool(supporting), "; ".join(parts) or "ok")
