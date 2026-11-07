"""Answers for failure attribution, and the correctness check applied to them."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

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
