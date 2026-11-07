"""Metric functions against values worked out by hand (see docs/metrics.md)."""

import math

import pytest

from ragl.gold import ResolvedSpan
from ragl.metrics import best_coverage, coverage, mean, score_ranking
from ragl.retrievers import ChunkRef


def span(doc, start, end, grade=1):
    return ResolvedSpan(doc, start, end, grade, "exact", 1.0)


def chunk(doc, start, end):
    return ChunkRef(f"{doc}#{start}-{end}", doc, start, end, 0.0)


def test_coverage_is_share_of_gold_span():
    g = span("a", 100, 200)
    assert coverage(chunk("a", 150, 400), g) == 0.5
    assert coverage(chunk("a", 0, 100), g) == 0.0  # touching, not overlapping
    assert coverage(chunk("a", 0, 1000), g) == 1.0
    assert coverage(chunk("b", 100, 200), g) == 0.0  # same offsets, other document


def test_threshold_is_inclusive():
    g = span("a", 0, 100)
    assert score_ranking([chunk("a", 50, 300)], [g], k=1).recall == 1.0  # exactly 0.50
    assert score_ranking([chunk("a", 51, 300)], [g], k=1).recall == 0.0  # 0.49


def test_graded_ndcg_fixture():
    # Gold: G1 = a[100,200) grade 3, G2 = a[500,600) grade 1.
    gold = [span("a", 100, 200, 3), span("a", 500, 600, 1)]
    ranked = [
        chunk("a", 0, 90),     # rank 1: covers nothing             -> gain 0
        chunk("a", 480, 560),  # rank 2: covers 60% of G2           -> gain 1
        chunk("a", 120, 260),  # rank 3: covers 80% of G1           -> gain 3
        chunk("a", 100, 200),  # rank 4: covers G1, already credited -> gain 0
    ]
    s = score_ranking(ranked, gold, k=4)
    assert s.gains == (0, 1, 3, 0)
    assert s.hit_rank == 2 and s.rr == 0.5 and s.recall == 1.0
    # DCG  = 1/log2(3) + 3/log2(4)   = 0.63093 + 1.5 = 2.13093
    # IDCG = 3/log2(2) + 1/log2(3)   = 3 + 0.63093   = 3.63093
    assert s.ndcg == pytest.approx(2.13093 / 3.63093, abs=1e-5)
    assert s.ndcg == pytest.approx(0.58688, abs=1e-5)


def test_cutoff_k_ignores_lower_ranks():
    gold = [span("a", 0, 10)]
    ranked = [chunk("a", 100, 200), chunk("a", 200, 300), chunk("a", 0, 10)]
    assert score_ranking(ranked, gold, k=2).recall == 0.0
    s3 = score_ranking(ranked, gold, k=3)
    assert s3.hit_rank == 3 and s3.rr == pytest.approx(1 / 3)
    assert s3.ndcg == pytest.approx((1 / math.log2(4)) / 1.0)  # = 0.5


def test_no_relevant_chunk_scores_zero():
    s = score_ranking([chunk("a", 0, 5)], [span("a", 50, 60)], k=1)
    assert (s.hit_rank, s.recall, s.rr, s.ndcg) == (None, 0.0, 0.0, 0.0)


def test_run_level_means_fixture():
    gold = [span("a", 0, 10)]
    hit1 = [chunk("a", 0, 10), chunk("a", 20, 30), chunk("a", 40, 50)]
    hit3 = [chunk("a", 20, 30), chunk("a", 40, 50), chunk("a", 0, 10)]
    miss = [chunk("a", 20, 30), chunk("a", 40, 50), chunk("a", 60, 70)]
    scores = [score_ranking(r, gold, k=3) for r in (hit1, hit3, miss)]
    assert mean([s.rr for s in scores]) == pytest.approx((1 + 1 / 3 + 0) / 3)  # MRR = 0.4444
    assert mean([s.recall for s in scores]) == pytest.approx(2 / 3)
    assert mean([s.ndcg for s in scores]) == pytest.approx((1 + 0.5 + 0) / 3)


def test_best_coverage_detects_split_span():
    gold = [span("a", 90, 110)]
    halves = [chunk("a", 0, 99), chunk("a", 99, 200)]  # cut 9 chars in: 45% / 55%
    assert best_coverage(halves, gold) == pytest.approx(0.55)
    thirds = [chunk("a", 0, 96), chunk("a", 96, 104), chunk("a", 104, 200)]
    assert best_coverage(thirds, gold) < 0.5
