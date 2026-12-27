"""Blind pairwise labeling, the logic behind ``ragl label``."""

from __future__ import annotations

import json

from ragl.hashing import sha256_text
from ragl.judge import Pair


def blind_order(pair: Pair) -> tuple[tuple[str, str], tuple[str, str]]:
    """The pair's (id, text) answers in an order fixed by the pair id, so position says nothing about the system."""
    a, b = (pair.a_id, pair.a_text), (pair.b_id, pair.b_text)
    return (b, a) if int(sha256_text(pair.pair_id), 16) % 2 else (a, b)


def label_rows(pair: Pair, choice: str) -> list[str]:
    """Two JSONL rows for a choice of ``1``, ``2`` or ``t``: the better answer gets 1, the other 0."""
    first, second = blind_order(pair)
    scores = {"1": (1, 0), "2": (0, 1), "t": (1, 1)}[choice]
    return [
        json.dumps({"question_id": pair.question_id, "answer_id": answer[0], "label": score}) + "\n"
        for answer, score in zip((first, second), scores)
    ]
