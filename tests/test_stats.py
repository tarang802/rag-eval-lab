import numpy as np
import pytest

from ragl.stats import bootstrap_mean, paired_bootstrap, wilson


def test_clear_improvement_is_labeled_improved():
    a = [0.0] * 40 + [1.0] * 10
    b = [1.0] * 45 + [0.0] * 5
    d = paired_bootstrap(a, b, "recall", resamples=2000, seed=1)
    assert d.label == "improved" and d.low > 0
    assert d.delta == pytest.approx(0.9 - 0.2)


def test_visible_difference_on_small_set_is_inconclusive():
    # Run B looks 10 points better (0.60 vs 0.50): 4 questions gained, 2 lost.
    # With 20 questions that is noise, and the interval must include zero.
    a = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    b = [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
    d = paired_bootstrap(a, b, "recall", resamples=10_000, seed=7)
    assert d.b - d.a == pytest.approx(0.10)
    assert d.low < 0 < d.high
    assert d.label == "inconclusive"


def test_regression_and_lower_is_better():
    a, b = [1.0] * 30, [0.0] * 30
    assert paired_bootstrap(a, b, resamples=500).label == "regressed"
    # Latency going down is an improvement.
    assert paired_bootstrap([100.0] * 30, [50.0] * 30, resamples=500, higher_is_better=False).label == "improved"


def test_identical_runs_are_inconclusive_with_zero_width_interval():
    d = paired_bootstrap([1, 0, 1], [1, 0, 1], resamples=500)
    assert (d.low, d.high, d.label) == (0.0, 0.0, "inconclusive")


def test_bootstrap_is_seeded_and_brackets_mean():
    values = np.linspace(0, 1, 37)
    one, two = bootstrap_mean(values, 3000, seed=5), bootstrap_mean(values, 3000, seed=5)
    assert one == two
    assert one.low < one.estimate < one.high


def test_misaligned_inputs_and_empty_input():
    with pytest.raises(ValueError):
        paired_bootstrap([1, 0], [1])
    assert paired_bootstrap([], []).label == "no data"


def test_wilson_interval_known_value():
    iv = wilson(10, 50)
    assert iv.estimate == pytest.approx(0.2)
    assert iv.low == pytest.approx(0.1124, abs=1e-3)
    assert iv.high == pytest.approx(0.3304, abs=1e-3)
