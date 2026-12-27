"""Embedders. The pinned name of an embedder is stored on every chunk set it indexes."""

from __future__ import annotations

import re
import zlib
from typing import Protocol

import httpx
import numpy as np


class Embedder(Protocol):
    @property
    def name(self) -> str:
        """Identity that changes whenever the vectors would change (model + weights digest)."""
        ...

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


_TOKEN = re.compile(r"\w+")


class HashingEmbedder:
    """Deterministic feature-hashing vectors over words and character trigrams.

    Needs no model download, so it runs in tests and CI. It is a lexical
    representation, not a semantic one: do not report it as a dense
    retriever result.
    """

    def __init__(self, dim: int = 256):
        self.dim = dim

    @property
    def name(self) -> str:
        return f"hashing:{self.dim}"

    def _vector(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        words = _TOKEN.findall(text.lower())
        features = words + [w[i:i + 3] for w in words for i in range(max(1, len(w) - 2))]
        for feature in features:
            h = zlib.crc32(feature.encode("utf-8"))
            vec[h % self.dim] += 1.0 if (h >> 16) & 1 else -1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._vector(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._vector(text)


def ollama_digest(client: httpx.Client, base_url: str, model: str) -> str:
    """Weights digest of a pulled model, so a re-pulled tag counts as a different model."""
    tags = client.get(f"{base_url}/api/tags").raise_for_status().json()
    wanted = {model, f"{model}:latest"}
    for m in tags.get("models", []):
        if m.get("name") in wanted or m.get("model") in wanted:
            return m["digest"]
    raise RuntimeError(f"Ollama has no model {model!r}; run `ollama pull {model}`")


class OllamaEmbedder:
    """Embeddings from a local Ollama server, pinned to the model's weights digest.

    ``query_prefix``/``document_prefix`` cover models trained with task
    prefixes (nomic-embed-text expects ``search_query: `` and
    ``search_document: ``).
    """

    def __init__(
        self,
        model: str = "nomic-embed-text",
        base_url: str = "http://localhost:11434",
        query_prefix: str = "",
        document_prefix: str = "",
        batch_size: int = 32,
        timeout: float = 120.0,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix
        self.batch_size = batch_size
        self.client = httpx.Client(timeout=timeout)
        self._digest: str | None = None

    @property
    def digest(self) -> str:
        if self._digest is None:
            self._digest = ollama_digest(self.client, self.base_url, self.model)
        return self._digest

    @property
    def name(self) -> str:
        prefixes = f"|q={self.query_prefix}|d={self.document_prefix}" if (self.query_prefix or self.document_prefix) else ""
        return f"ollama:{self.model}@{self.digest[:12]}{prefixes}"

    def _embed(self, texts: list[str]) -> np.ndarray:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            resp = self.client.post(f"{self.base_url}/api/embed", json={"model": self.model, "input": batch})
            out.extend(resp.raise_for_status().json()["embeddings"])
        return np.asarray(out, dtype=np.float32)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed([self.document_prefix + t for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([self.query_prefix + text])[0]


def build_embedder(spec: str | dict) -> Embedder:
    """``"hashing:256"``, ``"ollama:nomic-embed-text"`` or a dict with ``type`` and options."""
    if isinstance(spec, str):
        kind, _, arg = spec.partition(":")
        spec = {"type": kind}
        if kind == "hashing" and arg:
            spec["dim"] = int(arg)
        elif kind == "ollama" and arg:
            spec["model"] = arg
    spec = dict(spec)
    kind = spec.pop("type")
    if kind == "hashing":
        return HashingEmbedder(**spec)
    if kind == "ollama":
        return OllamaEmbedder(**spec)
    raise ValueError(f"unknown embedder type {kind!r}")
