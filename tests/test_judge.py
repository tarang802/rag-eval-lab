import json

import pytest

from ragl.judge import Pair, audit, cohen_kappa, load_human_labels, load_pairs, parse_verdict


class FakeJudge:
    """Prefers the longer answer; with ``position_bias`` it always picks whatever it reads first."""

    def __init__(self, position_bias=False, fail_after=None):
        self.position_bias = position_bias
        self.fail_after = fail_after
        self.calls = 0

    @property
    def model(self):
        return "fake:" + ("biased" if self.position_bias else "fair")

    @property
    def prompt_hash(self):
        return "p1"

    def judge(self, question, first, second):
        if self.fail_after is not None and self.calls >= self.fail_after:
            raise ConnectionError("judge API went away")
        self.calls += 1
        if self.position_bias:
            return "first", "1"
        if len(first) == len(second):
            return "tie", "tie"
        return ("first", "1") if len(first) > len(second) else ("second", "2")


def pairs(n=6):
    return [Pair(f"p{i}", f"q{i}", f"question {i}", f"q{i}-a", "short", f"q{i}-b", "a much longer answer" * (i % 2 + 1)) for i in range(n)]


def test_kappa_fixtures():
    # p_o = 2/4; p_e = (2/4)(2/4) + (2/4)(2/4) = 1/2; kappa = (0.5 - 0.5) / 0.5 = 0
    assert cohen_kappa(["a", "a", "b", "b"], ["a", "b", "b", "a"]) == pytest.approx(0.0)
    # p_o = 3/4; p_e = (2/4)(3/4) + (2/4)(1/4) = 1/2; kappa = (0.75 - 0.5) / 0.5 = 0.5
    assert cohen_kappa(["a", "a", "b", "b"], ["a", "a", "b", "a"]) == pytest.approx(0.5)
    assert cohen_kappa(["a", "b", "tie"], ["a", "b", "tie"]) == 1.0
    with pytest.raises(ValueError):
        cohen_kappa([], [])


def test_parse_verdict():
    assert parse_verdict("1") == "first"
    assert parse_verdict("Answer 2.") == "second"
    assert parse_verdict("<think>hmm 1 or 2</think>\nTie") == "tie"
    with pytest.raises(ValueError):
        parse_verdict("both are fine")


def test_fair_judge_never_flips_and_matches_humans(store):
    ps = pairs()
    humans = {(p.question_id, p.b_id): 1.0 for p in ps} | {(p.question_id, p.a_id): 0.0 for p in ps}
    out = audit(store, FakeJudge(), ps, humans, resamples=200)
    assert out["flip_rate"]["estimate"] == 0.0
    assert out["verdicts"]["b"] == 6
    assert out["human_agreement"]["kappa"]["estimate"] == 1.0
    assert "Only 6" in out["human_agreement"]["caveat"]


def test_position_biased_judge_flips_every_pair(store):
    out = audit(store, FakeJudge(position_bias=True), pairs(), resamples=200)
    assert out["flip_rate"]["estimate"] == 1.0 and out["first_position_share"] == 1.0
    assert out["verdicts"]["inconsistent"] == 6


def test_interrupted_audit_resumes_without_repeating_calls(store):
    ps = pairs()
    first = FakeJudge(fail_after=5)
    with pytest.raises(ConnectionError):
        audit(store, first, ps, judge_run_id="run1")
    assert first.calls == 5

    second = FakeJudge()
    out = audit(store, second, ps, judge_run_id="run1")
    assert second.calls == 12 - 5  # only the calls that never completed
    assert out["calls_cached"] == 5 and out["calls_made"] == 7

    third = FakeJudge()
    audit(store, third, ps, judge_run_id="run1")
    assert third.calls == 0  # nothing is ever judged twice


def test_loaders(tmp_path):
    (tmp_path / "pairs.jsonl").write_text(
        json.dumps({"pair_id": "x", "question_id": "q", "question": "?", "answers": [{"id": "a1", "text": "A"}, {"id": "a2", "text": "B"}]}) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "labels.jsonl").write_text(json.dumps({"question_id": "q", "answer_id": "a1", "label": 2}) + "\n", encoding="utf-8")
    [p] = load_pairs(tmp_path / "pairs.jsonl")
    assert (p.a_id, p.b_text) == ("a1", "B")
    assert load_human_labels(tmp_path / "labels.jsonl") == {("q", "a1"): 2.0}
