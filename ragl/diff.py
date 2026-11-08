"""Compare two runs: which metrics moved (with intervals), which questions regressed, and why."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ragl.metrics import METRICS
from ragl.stats import Difference, paired_bootstrap
from ragl.store import Store


@dataclass
class QuestionChange:
    question_id: str
    split: str
    rank_a: int | None
    rank_b: int | None
    reason: str
    attribution_a: str
    attribution_b: str


@dataclass
class RunDiff:
    run_a: dict
    run_b: dict
    n_paired: int
    metrics: list[Difference]
    splits: dict[str, list[Difference]]
    latency: Difference | None
    regressed: list[QuestionChange]
    improved: list[QuestionChange]
    newly_unresolvable: list[dict]
    newly_resolved: list[str]
    attribution_a: dict[str, int]
    attribution_b: dict[str, int]
    transitions: dict[str, int]
    warnings: list[str] = field(default_factory=list)

    @property
    def regressions(self) -> list[Difference]:
        return [d for d in self.metrics if d.label == "regressed"]


def _reason(a: dict, b: dict, k: int) -> str:
    """Best explanation the stored details support for why a question got worse."""
    da, db = a["detail"], b["detail"]
    if db.get("span_retrievable") is False:
        return f"gold span split across chunks in B: best single-chunk coverage {db['best_coverage']:.2f}, below the relevance threshold"
    if db.get("best_coverage") is not None and da.get("best_coverage") is not None and db["best_coverage"] < 1 <= da["best_coverage"]:
        return f"gold span now split across chunks: best single-chunk coverage {db['best_coverage']:.2f} (whole in A)"
    methods_a = {s[4] for s in da["gold_spans"]}
    methods_b = {s[4] for s in db["gold_spans"]}
    if "fuzzy" in methods_b and "fuzzy" not in methods_a:
        return "gold quote only matched fuzzily in B: the passage was edited"
    if b["gold_hit_rank"] is None:
        return f"relevant chunk fell out of the top {k}"
    return f"relevant chunk ranked lower ({a['gold_hit_rank']} -> {b['gold_hit_rank']})"


def compare(store: Store, ref_a: str | int, ref_b: str | int, resamples: int | None = None, seed: int | None = None) -> RunDiff:
    run_a, run_b = store.get_run(ref_a), store.get_run(ref_b)
    res_a = {r["question_id"]: r for r in store.run_results(run_a["id"])}
    res_b = {r["question_id"]: r for r in store.run_results(run_b["id"])}
    resamples = resamples or int(run_b["config"].get("bootstrap_resamples", 10_000))
    seed = int(run_b["config"].get("seed", 0)) if seed is None else seed

    warnings: list[str] = []
    if run_a["environment"].get("gold_hash") != run_b["environment"].get("gold_hash"):
        warnings.append("the runs used different gold files; only questions present in both are compared")
    if run_a["k"] != run_b["k"]:
        warnings.append(f"k differs ({run_a['k']} vs {run_b['k']}); rank metrics are not on the same scale")
    if run_a["config"].get("relevance_threshold") != run_b["config"].get("relevance_threshold"):
        warnings.append("the runs used different relevance thresholds")

    paired = sorted(q for q in res_a.keys() & res_b.keys() if res_a[q]["status"] != "unresolvable" and res_b[q]["status"] != "unresolvable")

    def diffs(qids: list[str]) -> list[Difference]:
        return [
            paired_bootstrap(
                [res_a[q]["scores"][m] for q in qids], [res_b[q]["scores"][m] for q in qids], m, resamples, seed
            )
            for m in METRICS
        ]

    splits = sorted({res_b[q]["split"] for q in paired})
    common = sorted(res_a.keys() & res_b.keys())
    latency = (
        paired_bootstrap(
            [res_a[q]["latency_ms"] for q in common], [res_b[q]["latency_ms"] for q in common],
            "latency_ms", resamples, seed, higher_is_better=False,
        )
        if common
        else None
    )

    regressed, improved = [], []
    transitions: dict[str, int] = {}
    for q in paired:
        a, b = res_a[q], res_b[q]
        la, lb = a["detail"]["attribution"], b["detail"]["attribution"]
        if la != lb:
            key = f"{la} -> {lb}"
            transitions[key] = transitions.get(key, 0) + 1
        rr_a, rr_b = a["scores"]["mrr"], b["scores"]["mrr"]
        if rr_b < rr_a:
            regressed.append(QuestionChange(q, b["split"], a["gold_hit_rank"], b["gold_hit_rank"], _reason(a, b, run_b["k"]), la, lb))
        elif rr_b > rr_a:
            improved.append(QuestionChange(q, b["split"], a["gold_hit_rank"], b["gold_hit_rank"], "", la, lb))

    newly_unresolvable = [
        {"question_id": q, "problems": res_b[q]["detail"]["problems"]}
        for q in common
        if res_a[q]["status"] != "unresolvable" and res_b[q]["status"] == "unresolvable"
    ]
    newly_resolved = [q for q in common if res_a[q]["status"] == "unresolvable" and res_b[q]["status"] != "unresolvable"]

    def counts(results: dict[str, dict]) -> dict[str, int]:
        out: dict[str, int] = {}
        for r in results.values():
            label = r["detail"]["attribution"]
            out[label] = out.get(label, 0) + 1
        return dict(sorted(out.items()))

    regressed.sort(key=lambda c: (c.rank_b is not None, c.question_id))
    return RunDiff(
        run_a=run_a,
        run_b=run_b,
        n_paired=len(paired),
        metrics=diffs(paired),
        splits={s: diffs([q for q in paired if res_b[q]["split"] == s]) for s in splits},
        latency=latency,
        regressed=regressed,
        improved=improved,
        newly_unresolvable=newly_unresolvable,
        newly_resolved=newly_resolved,
        attribution_a=counts(res_a),
        attribution_b=counts(res_b),
        transitions=dict(sorted(transitions.items())),
        warnings=warnings,
    )


def lexical_gap(store: Store, bm25_ref: str | int, dense_ref: str | int, resamples: int = 10_000, seed: int = 0, threshold: float = 0.15) -> dict[str, Any]:
    """BM25 minus dense recall on each split.

    If keyword search wins by a wide margin on the main split but not on the
    paraphrased one, the main questions probably copy the documents' wording
    and flatter BM25.
    """
    a = {r["question_id"]: r for r in store.run_results(store.get_run(dense_ref)["id"])}
    b = {r["question_id"]: r for r in store.run_results(store.get_run(bm25_ref)["id"])}
    out: dict[str, Any] = {"splits": {}, "warning": None}
    for split in ("main", "paraphrased", "holdout"):
        qids = sorted(q for q in a.keys() & b.keys() if a[q]["split"] == split and a[q]["status"] != "unresolvable" and b[q]["status"] != "unresolvable")
        if qids:
            out["splits"][split] = paired_bootstrap(
                [a[q]["scores"]["recall"] for q in qids], [b[q]["scores"]["recall"] for q in qids], "recall", resamples, seed
            )
    main, para = out["splits"].get("main"), out["splits"].get("paraphrased")
    if main and para and main.delta - para.delta > threshold:
        out["warning"] = (
            f"BM25 leads dense by {main.delta:+.2f} recall on main but {para.delta:+.2f} on paraphrased: "
            "main questions likely reuse document wording (lexical leakage)"
        )
    return out
