"""Markdown rendering for runs, diffs, the lexical-gap check and judge audits."""

from __future__ import annotations

from typing import Any

from ragl.diff import RunDiff
from ragl.metrics import METRICS
from ragl.stats import Difference

LABELS = {"recall": "Recall@K", "mrr": "MRR", "ndcg": "nDCG@K", "latency_ms": "latency ms"}


def _iv(block: dict) -> str:
    if block.get("n", 0) == 0:
        return "n/a"
    return f"{block['estimate']:.3f} [{block['low']:.3f}, {block['high']:.3f}]"


def _signed(x: float) -> str:
    return f"{x:+.3f}"


def run_table(runs: list[dict]) -> str:
    lines = [
        "| run | corpus | retriever | k | n | " + " | ".join(LABELS[m] + " (95% CI)" for m in METRICS) + " | p95 ms | unresolvable |",
        "|---|---|---|---|---|" + "---|" * len(METRICS) + "---|---|",
    ]
    for r in runs:
        m = r["metrics"]
        lines.append(
            f"| {r['id']} `{r['name']}` | {r['corpus_version']} | {r['retriever']} | {r['k']} | {m['overall']['n']} | "
            + " | ".join(_iv(m["overall"][x]) for x in METRICS)
            + f" | {m['latency_ms']['p95']:.1f} | {m['counts']['unresolvable']} |"
        )
    return "\n".join(lines)


def split_table(run: dict) -> str:
    lines = ["| split | n | " + " | ".join(LABELS[m] for m in METRICS) + " |", "|---|---|" + "---|" * len(METRICS)]
    for split, block in run["metrics"]["splits"].items():
        lines.append(f"| {split} | {block['n']} | " + " | ".join(_iv(block[m]) for m in METRICS) + " |")
    return "\n".join(lines)


def diff_rows(diffs: list[Difference]) -> list[str]:
    return [
        f"| {LABELS.get(d.metric, d.metric)} | {d.a:.3f} | {d.b:.3f} | {_signed(d.delta)} | [{_signed(d.low)}, {_signed(d.high)}] | **{d.label}** |"
        for d in diffs
    ]


def render_diff(d: RunDiff) -> str:
    a, b = d.run_a, d.run_b
    out = [
        f"## Run {a['id']} `{a['name']}` -> run {b['id']} `{b['name']}`",
        "",
        f"A: corpus {a['corpus_version']}, {a['retriever']}, chunk set {a['chunk_set']}  ",
        f"B: corpus {b['corpus_version']}, {b['retriever']}, chunk set {b['chunk_set']}  ",
        f"Paired questions: {d.n_paired}. Intervals: paired bootstrap, 95%.",
        "",
    ]
    out += [f"> warning: {w}" for w in d.warnings]
    out += ["", "| metric | A | B | B - A | 95% CI | verdict |", "|---|---|---|---|---|---|", *diff_rows(d.metrics)]
    if d.latency:
        out += diff_rows([d.latency])
    for split, diffs in d.splits.items():
        out += ["", f"**{split}** split", "", "| metric | A | B | B - A | 95% CI | verdict |", "|---|---|---|---|---|---|", *diff_rows(diffs)]

    out += ["", f"### Regressed questions ({len(d.regressed)})", ""]
    if d.regressed:
        out += ["| question | split | rank A | rank B | why | attribution A -> B |", "|---|---|---|---|---|---|"]
        for c in d.regressed:
            out.append(
                f"| {c.question_id} | {c.split} | {c.rank_a or '-'} | {c.rank_b or '-'} | {c.reason} | {c.attribution_a} -> {c.attribution_b} |"
            )
    else:
        out.append("None.")
    if d.improved:
        out += ["", f"### Improved questions ({len(d.improved)})", ""]
        out.append(", ".join(f"{c.question_id} ({c.rank_a or '-'} -> {c.rank_b or '-'})" for c in d.improved))
    if d.newly_unresolvable:
        out += ["", f"### Gold no longer resolvable in B ({len(d.newly_unresolvable)})", ""]
        out += [f"- {x['question_id']}: {'; '.join(x['problems'])}" for x in d.newly_unresolvable]
    if d.newly_resolved:
        out += ["", f"Resolvable again in B: {', '.join(d.newly_resolved)}"]

    labels = sorted(set(d.attribution_a) | set(d.attribution_b))
    out += ["", "### Attribution", "", "| label | A | B |", "|---|---|---|"]
    out += [f"| {lab} | {d.attribution_a.get(lab, 0)} | {d.attribution_b.get(lab, 0)} |" for lab in labels]
    if d.transitions:
        out += ["", "Changes: " + ", ".join(f"{k} ({v})" for k, v in d.transitions.items())]
    return "\n".join(out)


def render_lexical_gap(gap: dict[str, Any], bm25: dict, dense: dict) -> str:
    out = [
        f"## Lexical-overlap check: run {bm25['id']} `{bm25['name']}` (BM25) vs run {dense['id']} `{dense['name']}` (dense)",
        "",
        "| split | dense recall | BM25 recall | BM25 - dense | 95% CI | verdict |",
        "|---|---|---|---|---|---|",
    ]
    for split, d in gap["splits"].items():
        out.append(f"| {split} | {d.a:.3f} | {d.b:.3f} | {_signed(d.delta)} | [{_signed(d.low)}, {_signed(d.high)}] | {d.label} |")
    out += ["", f"> warning: {gap['warning']}" if gap["warning"] else "No sign of lexical leakage between splits."]
    return "\n".join(out)


def render_judge_audit(audit: dict) -> str:
    flip = audit["flip_rate"]
    out = [
        f"## Judge audit `{audit['judge_run_id']}` ({audit['judge']})",
        "",
        f"- Pairs judged in both orders: {audit['pairs']}",
        f"- Order flip rate: {flip['estimate']:.3f} (95% Wilson [{flip['low']:.3f}, {flip['high']:.3f}])",
        f"- First-position win share: {audit['first_position_share']:.3f}",
        f"- Judge calls: {audit['calls_made']} made, {audit['calls_cached']} served from cache",
    ]
    agreement = audit.get("human_agreement")
    if agreement:
        k = agreement["kappa"]
        out.append(
            f"- Agreement with human labels: Cohen's kappa {k['estimate']:.3f} (95% bootstrap [{k['low']:.3f}, {k['high']:.3f}]) "
            f"on {agreement['n']} pairs; raw agreement {agreement['raw_agreement']:.3f}"
        )
        if agreement.get("caveat"):
            out.append(f"\n> {agreement['caveat']}")
    else:
        out.append("- No human labels supplied: agreement not measured.")
    return "\n".join(out)


def render_report(runs: list[dict], diffs: list[RunDiff], extras: list[str] | None = None) -> str:
    out = ["# rag-eval-lab report", ""]
    if runs:
        out += ["## Runs", "", run_table(runs), ""]
        for r in runs:
            out += [f"### Run {r['id']} `{r['name']}` by split", "", split_table(r), ""]
            counts = r["metrics"]["counts"]
            if counts["span_split_across_chunks"]:
                out.append(f"{counts['span_split_across_chunks']} question(s) have a gold span no single chunk covers.\n")
            if r["metrics"]["attribution"]:
                out.append("Attribution: " + ", ".join(f"{k} {v}" for k, v in r["metrics"]["attribution"].items()) + "\n")
    for d in diffs:
        out += [render_diff(d), ""]
    for e in extras or []:
        out += [e, ""]
    return "\n".join(out).rstrip() + "\n"
