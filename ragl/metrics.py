"""Ranking metrics over span-based relevance. Definitions live in docs/metrics.md."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Protocol, Sequence

from ragl.gold import ResolvedSpan

DEFAULT_RELEVANCE_THRESHOLD = 0.5
METRICS = ("recall", "mrr", "ndcg")


class Span(Protocol):
    doc_id: str
    start: int
    end: int


def coverage(chunk: Span, gold: ResolvedSpan) -> float:
    """Share of the gold span's characters that fall inside the chunk."""
    if chunk.doc_id != gold.doc_id or gold.end <= gold.start:
        return 0.0
    overlap = min(chunk.end, gold.end) - max(chunk.start, gold.start)
    return max(0, overlap) / (gold.end - gold.start)


def is_relevant(chunk: Span, gold: ResolvedSpan, threshold: float = DEFAULT_RELEVANCE_THRESHOLD) -> bool:
    return coverage(chunk, gold) >= threshold


@dataclass(frozen=True)
class QuestionScore:
    hit_rank: int | None  # 1-based rank of the first relevant chunk within the top k
    recall: float  # 1.0 if any relevant chunk is in the top k
    rr: float  # reciprocal rank of the first relevant chunk, 0 if none
    ndcg: float
    gains: tuple[int, ...]  # gain credited at each rank

    def as_dict(self) -> dict:
        return {"recall": self.recall, "mrr": self.rr, "ndcg": self.ndcg}


def score_ranking(
    ranked: Sequence[Span],
    gold: Sequence[ResolvedSpan],
    k: int,
    threshold: float = DEFAULT_RELEVANCE_THRESHOLD,
) -> QuestionScore:
    """Score one question's ranked list against its resolved gold spans.

    Each gold span is credited once: the first chunk covering it earns its
    grade as gain, later chunks covering the same span earn nothing. That
    keeps overlapping chunks from pushing nDCG above 1.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    top = list(ranked)[:k]
    credited: set[int] = set()
    gains: list[int] = []
    hit_rank: int | None = None
    for rank, chunk in enumerate(top, start=1):
        best_gain, best_idx = 0, None
        for i, g in enumerate(gold):
            if is_relevant(chunk, g, threshold):
                if hit_rank is None:
                    hit_rank = rank
                if i not in credited and g.grade > best_gain:
                    best_gain, best_idx = g.grade, i
        if best_idx is not None:
            credited.add(best_idx)
        gains.append(best_gain)

    dcg = sum(gain / math.log2(rank + 1) for rank, gain in enumerate(gains, start=1))
    ideal = sorted((g.grade for g in gold), reverse=True)[:k]
    idcg = sum(gain / math.log2(rank + 1) for rank, gain in enumerate(ideal, start=1))
    return QuestionScore(
        hit_rank=hit_rank,
        recall=1.0 if hit_rank is not None else 0.0,
        rr=1.0 / hit_rank if hit_rank is not None else 0.0,
        ndcg=dcg / idcg if idcg > 0 else 0.0,
        gains=tuple(gains),
    )


def best_coverage(chunks: Iterable[Span], gold: Sequence[ResolvedSpan]) -> float:
    """Highest coverage any single chunk in the set achieves for any gold span.

    Below the relevance threshold the question cannot be answered by any
    retriever over this chunk set: the gold span is split across chunks.
    """
    best = 0.0
    for chunk in chunks:
        for g in gold:
            best = max(best, coverage(chunk, g))
    return best


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else float("nan")
