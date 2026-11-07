"""Bootstrap intervals. Small question sets are noisy; every reported difference carries one."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np

DEFAULT_RESAMPLES = 10_000
_BATCH = 2_000  # resample rows generated at a time, to bound memory on large sets


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float
    n: int

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Difference:
    metric: str
    a: float
    b: float
    delta: float  # mean(b - a)
    low: float
    high: float
    n: int
    label: str  # improved | regressed | inconclusive | no data

    def as_dict(self) -> dict:
        return asdict(self)


def _resampled_means(values: np.ndarray, resamples: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(values)
    out = np.empty(resamples)
    for start in range(0, resamples, _BATCH):
        rows = min(_BATCH, resamples - start)
        idx = rng.integers(0, n, size=(rows, n))
        out[start:start + rows] = values[idx].mean(axis=1)
    return out


def bootstrap_mean(values: Sequence[float], resamples: int = DEFAULT_RESAMPLES, seed: int = 0, confidence: float = 0.95) -> Interval:
    """Percentile bootstrap interval for the mean of one run's per-question scores."""
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return Interval(math.nan, math.nan, math.nan, 0)
    means = _resampled_means(arr, resamples, seed)
    tail = (1 - confidence) / 2 * 100
    low, high = np.percentile(means, [tail, 100 - tail])
    return Interval(float(arr.mean()), float(low), float(high), len(arr))


def paired_bootstrap(
    a: Sequence[float],
    b: Sequence[float],
    metric: str = "",
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = 0,
    confidence: float = 0.95,
    higher_is_better: bool = True,
) -> Difference:
    """Interval for mean(b - a) over paired questions; resamples question indices.

    ``a[i]`` and ``b[i]`` must be the same question. The change is
    ``inconclusive`` whenever the interval includes zero.
    """
    if len(a) != len(b):
        raise ValueError("paired bootstrap needs equal-length, aligned inputs")
    xa, xb = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(xa) == 0:
        return Difference(metric, math.nan, math.nan, math.nan, math.nan, math.nan, 0, "no data")
    diffs = xb - xa
    means = _resampled_means(diffs, resamples, seed)
    tail = (1 - confidence) / 2 * 100
    low, high = (float(v) for v in np.percentile(means, [tail, 100 - tail]))
    if low > 0:
        label = "improved" if higher_is_better else "regressed"
    elif high < 0:
        label = "regressed" if higher_is_better else "improved"
    else:
        label = "inconclusive"
    return Difference(metric, float(xa.mean()), float(xb.mean()), float(diffs.mean()), low, high, len(xa), label)


def wilson(successes: int, n: int, confidence: float = 0.95) -> Interval:
    """Wilson score interval for a proportion (used for judge flip rates)."""
    if n == 0:
        return Interval(math.nan, math.nan, math.nan, 0)
    z = {0.90: 1.6448536, 0.95: 1.9599640, 0.99: 2.5758293}.get(confidence)
    if z is None:
        raise ValueError("confidence must be 0.90, 0.95 or 0.99")
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return Interval(p, max(0.0, centre - half), min(1.0, centre + half), n)
