"""Answers for failure attribution, and the correctness check applied to them."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

import httpx

from ragl.embed import ollama_digest
from ragl.gold import Question, normalize
from ragl.hashing import sha256_text
from ragl.retrievers import ChunkRef


class Generator(Protocol):
    @property
    def name(self) -> str: ...

    def answer(self, question: Question, retrieved: list[ChunkRef]) -> str | None: ...


class AnswersFile:
    """Pre-computed answers, one JSON object per line: ``{"question_id": ..., "answer": ...}``."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        text = self.path.read_text(encoding="utf-8")
        self.content_hash = sha256_text(text.replace("\r\n", "\n"))
        self.answers: dict[str, str] = {}
        for line in text.splitlines():
            if line.strip():
                row = json.loads(line)
                self.answers[str(row["question_id"])] = str(row["answer"])

    @property
    def name(self) -> str:
        return f"answers-file({self.content_hash[:12]})"

    def answer(self, question: Question, retrieved: list[ChunkRef]) -> str | None:
        return self.answers.get(question.question_id)


GROUNDED_PROMPT = """Answer the question using only the passages below. Reply with one short sentence.
If the passages do not contain the answer, reply exactly: Not found.

{passages}

Question: {question}
Answer:"""

CLOSED_BOOK_PROMPT = """Answer the question about a company's employee handbook. Reply with one short sentence.

Question: {question}
Answer:"""


class OllamaGenerator:
    """Answers from the retrieved passages with a local model (temperature 0, fixed seed).

    With nothing retrieved it answers closed-book, which is how the judge
    audit gets answers written without evidence.
    """

    def __init__(self, model: str = "llama3.2:3b", base_url: str = "http://localhost:11434", seed: int = 0, timeout: float = 300.0, client: httpx.Client | None = None):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.seed = seed
        self.client = client or httpx.Client(timeout=timeout)
        self.docs: dict[str, str] = {}
        self._digest: str | None = None

    @property
    def name(self) -> str:
        if self._digest is None:
            self._digest = ollama_digest(self.client, self.base_url, self.model)
        prompts = sha256_text(GROUNDED_PROMPT + CLOSED_BOOK_PROMPT)[:8]
        return f"ollama:{self.model}@{self._digest[:12]}|seed={self.seed}|prompt={prompts}"

    def bind_corpus(self, docs: dict[str, str]) -> None:
        self.docs = docs

    def answer(self, question: Question, retrieved: list[ChunkRef]) -> str | None:
        # start < 0 marks a chunk that could not be placed in the corpus text.
        passages = [self.docs[r.doc_id][r.start:r.end] for r in retrieved if r.start >= 0]
        if passages:
            numbered = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages, start=1))
            prompt = GROUNDED_PROMPT.format(passages=numbered, question=question.question)
        else:
            prompt = CLOSED_BOOK_PROMPT.format(question=question.question)
        resp = self.client.post(
            f"{self.base_url}/api/generate",
            json={"model": self.model, "prompt": prompt, "stream": False,
                  "options": {"temperature": 0, "seed": self.seed, "num_predict": 80}},
        )
        return resp.raise_for_status().json()["response"].strip()


def is_correct(answer: str | None, accepted: tuple[str, ...]) -> bool | None:
    """True if the normalised answer contains an accepted answer; None when it cannot be judged."""
    if answer is None or not accepted:
        return None
    norm = normalize(answer)
    return any(normalize(a) in norm for a in accepted)


def attribute(in_top_k: bool, correct: bool | None) -> str:
    """Rule: evidence retrieved + wrong = generation; not retrieved + wrong = retrieval;
    right without the evidence = lucky_or_leaked."""
    if correct is None:
        return "hit" if in_top_k else "miss"
    if in_top_k:
        return "ok" if correct else "generation"
    return "lucky_or_leaked" if correct else "retrieval"
