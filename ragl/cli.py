"""``ragl`` command line."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
import yaml

from ragl import pipeline
from ragl.corpus import EmptyCorpusError
from ragl.diff import compare, lexical_gap
from ragl.gold import load_gold, resolve_all
from ragl.metrics import METRICS
from ragl.report import render_diff, render_lexical_gap, render_report, run_table
from ragl.runner import execute, load_config
from ragl.store import Store, StoreError, open_store

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Did retrieval get better or worse, and why?")
state: dict[str, Optional[str]] = {"db": None}


@app.callback()
def main(db: Optional[str] = typer.Option(None, "--db", envvar="RAGL_DATABASE_URL", help="postgresql://... or a SQLite path")) -> None:
    state["db"] = db


def _store() -> Store:
    return open_store(state["db"])


def _params(pairs: list[str]) -> dict:
    out = {}
    for pair in pairs:
        key, _, value = pair.partition("=")
        out[key] = yaml.safe_load(value)
    return out


def _fail(message: str) -> None:
    typer.secho(message, fg="red", err=True)
    raise typer.Exit(2)


def _write(text: str, out: Optional[Path]) -> None:
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        typer.echo(f"wrote {out}")
    else:
        typer.echo(text)


@app.command()
def ingest(directory: Path, label: str = typer.Option(..., "--label")) -> None:
    """Stage a document directory as a corpus version (invisible until indexed)."""
    try:
        version, duplicates = pipeline.ingest(_store(), directory, label)
    except (EmptyCorpusError, FileNotFoundError, StoreError) as e:
        _fail(str(e))
    for skipped, kept in duplicates:
        typer.secho(f"duplicate: {skipped} has the same content as {kept}; skipped", fg="yellow")
    typer.echo(f"staged corpus {version.label} ({version.manifest_hash[:12]}), published={version.published}")


@app.command()
def chunk(
    corpus: str = typer.Option(..., "--corpus"),
    chunker: str = typer.Option("fixed", "--chunker", help="fixed | structure"),
    param: list[str] = typer.Option([], "--param", help="key=value, repeatable (size=800, overlap=100, max_chars=1000)"),
) -> None:
    """Chunk a corpus version into a staged chunk set."""
    try:
        cs = pipeline.chunk(_store(), corpus, chunker, _params(param))
    except (StoreError, ValueError, TypeError) as e:
        _fail(str(e))
    typer.echo(f"chunk set {cs.id}: {cs.chunker_name} {cs.params} ({cs.content_hash[:12]})")


@app.command()
def index(
    chunk_set: int = typer.Option(..., "--chunk-set"),
    embedder: str = typer.Option("none", "--embedder", help="none | hashing:256 | ollama:<model>"),
) -> None:
    """Embed a chunk set and publish it with its corpus version in one transaction."""
    try:
        cs = pipeline.index(_store(), chunk_set, embedder)
    except (StoreError, RuntimeError) as e:
        _fail(str(e))
    typer.echo(f"published chunk set {cs.id} (embedder: {cs.embedder or 'none'})")


@app.command()
def build(
    directory: Path,
    label: str = typer.Option(..., "--label"),
    chunker: str = typer.Option("fixed", "--chunker"),
    param: list[str] = typer.Option([], "--param"),
    embedder: str = typer.Option("none", "--embedder"),
) -> None:
    """ingest + chunk + index in one go."""
    ingest(directory, label)
    store = _store()
    cs = pipeline.chunk(store, label, chunker, _params(param))
    cs = pipeline.index(store, cs.id, embedder)
    typer.echo(f"published chunk set {cs.id}: {cs.chunker_name} {cs.params} (embedder: {cs.embedder or 'none'})")


@app.command("eval")
def eval_(config: Path = typer.Option(..., "--config"), name: Optional[str] = typer.Option(None, "--name")) -> None:
    """Run a labeled question set against a retriever and store the run."""
    try:
        outcome = execute(_store(), load_config(config, name=name))
    except (StoreError, ValueError, FileNotFoundError) as e:
        _fail(str(e))
    run = outcome.run
    typer.echo(run_table([run]))
    typer.echo(f"\nrun {outcome.run_id}  config_hash {run['config_hash'][:12]}  result_hash {run['result_hash'][:12]}")
    counts = run["metrics"]["counts"]
    if counts["unresolvable"]:
        typer.secho(f"{counts['unresolvable']} question(s) unresolvable in this corpus version (see `ragl resolve`)", fg="yellow")


@app.command()
def runs() -> None:
    """List stored runs."""
    typer.echo(run_table(_store().list_runs()))


@app.command()
def resolve(corpus: str = typer.Option(..., "--corpus"), gold: Path = typer.Option(..., "--gold")) -> None:
    """Show how each gold quote resolves against a corpus version."""
    store = _store()
    version = store.get_version(corpus, include_unpublished=True)
    docs = {d.doc_id: d.text for d in store.documents(version.id)}
    gold_set = load_gold(gold)
    bad = 0
    for qid, res in resolve_all(gold_set, docs).items():
        methods = ",".join(s.method for s in res.spans) or "-"
        if res.status != "resolved" or "fuzzy" in methods:
            bad += res.status != "resolved"
            typer.echo(f"{qid:<20} {res.status:<13} {methods:<12} {'; '.join(res.problems)}")
    typer.echo(f"{len(gold_set.questions)} questions, {bad} not fully resolved in {corpus}")


@app.command()
def diff(run_a: str, run_b: str, out: Optional[Path] = typer.Option(None, "--out")) -> None:
    """Compare two runs: metric changes with intervals, regressed questions, attribution."""
    try:
        _write(render_diff(compare(_store(), run_a, run_b)), out)
    except StoreError as e:
        _fail(str(e))


@app.command()
def report(
    run: list[str] = typer.Option([], "--run", help="run id or name, repeatable"),
    diff_pair: list[str] = typer.Option([], "--diff", help="A:B, repeatable"),
    lexical: Optional[str] = typer.Option(None, "--lexical", help="BM25_RUN:DENSE_RUN"),
    out: Optional[Path] = typer.Option(None, "--out"),
) -> None:
    """Write a markdown report of runs, diffs and the lexical-overlap check."""
    store = _store()
    runs_ = [store.get_run(r) for r in run] if run else store.list_runs()
    diffs = [compare(store, *pair.split(":", 1)) for pair in diff_pair]
    extras = []
    if lexical:
        bm25_ref, dense_ref = lexical.split(":", 1)
        extras.append(render_lexical_gap(lexical_gap(store, bm25_ref, dense_ref), store.get_run(bm25_ref), store.get_run(dense_ref)))
    _write(render_report(runs_, diffs, extras), out)


@app.command()
def gate(
    baseline: str = typer.Option(..., "--baseline"),
    candidate: str = typer.Option(..., "--candidate"),
    metric: list[str] = typer.Option(list(METRICS), "--metric"),
    lexical: Optional[str] = typer.Option(None, "--lexical", help="BM25_RUN:DENSE_RUN; fail on a lexical-leakage warning"),
    out: Optional[Path] = typer.Option(None, "--out"),
) -> None:
    """Exit 1 when a metric regresses beyond its interval (or the holdout check warns)."""
    store = _store()
    d = compare(store, baseline, candidate)
    text = render_diff(d)
    failures = [x for x in d.metrics if x.metric in metric and x.label == "regressed"]
    if lexical:
        bm25_ref, dense_ref = lexical.split(":", 1)
        gap = lexical_gap(store, bm25_ref, dense_ref)
        text += "\n\n" + render_lexical_gap(gap, store.get_run(bm25_ref), store.get_run(dense_ref))
        if gap["warning"]:
            failures.append(gap["warning"])
    _write(text, out)
    if failures:
        for f in failures:
            msg = f if isinstance(f, str) else f"{f.metric} regressed: {f.delta:+.3f} [{f.low:+.3f}, {f.high:+.3f}]"
            typer.secho(f"GATE FAILED: {msg}", fg="red", err=True)
        raise typer.Exit(1)
    typer.secho("gate passed: no metric regressed beyond its interval", fg="green")


@app.command("judge-audit")
def judge_audit(
    pairs: Path = typer.Option(..., "--pairs", help="JSONL of answer pairs"),
    human_labels: Optional[Path] = typer.Option(None, "--human-labels", help="JSONL of human labels"),
    model: str = typer.Option("llama3.2:3b", "--model", help="Ollama model used as judge"),
    seed: int = typer.Option(0, "--seed"),
    run_id: Optional[str] = typer.Option(None, "--run-id", help="reuse to resume an interrupted audit"),
    out: Optional[Path] = typer.Option(None, "--out"),
) -> None:
    """Judge every answer pair in both orders: flip rate, position bias, kappa vs humans."""
    from ragl.judge import OllamaJudge, audit, load_human_labels, load_pairs
    from ragl.report import render_judge_audit

    result = audit(
        _store(),
        OllamaJudge(model, seed=seed),
        load_pairs(pairs),
        load_human_labels(human_labels) if human_labels else None,
        judge_run_id=run_id,
        seed=seed,
    )
    _write(render_judge_audit(result), out)


@app.command()
def label(
    pairs: Path = typer.Option(..., "--pairs", help="JSONL of answer pairs"),
    out: Path = typer.Option(..., "--out", help="JSONL of human labels, appended to"),
) -> None:
    """Label answer pairs by hand, blind to which system wrote them; stop with q and resume later."""
    from ragl.judge import load_human_labels, load_pairs
    from ragl.labeling import blind_order, label_rows

    done = load_human_labels(out) if out.exists() else {}
    todo = [p for p in load_pairs(pairs) if (p.question_id, p.a_id) not in done]
    out.parent.mkdir(parents=True, exist_ok=True)
    for i, pair in enumerate(todo, start=1):
        first, second = blind_order(pair)
        typer.echo(f"\n[{i}/{len(todo)}] {pair.question}\n\n  1: {first[1]}\n  2: {second[1]}\n")
        choice = ""
        while choice not in ("1", "2", "t", "q"):
            choice = typer.prompt("Better answer? 1, 2, t(ie), q(uit)").strip().lower()
        if choice == "q":
            break
        with out.open("a", encoding="utf-8") as f:
            f.writelines(label_rows(pair, choice))


@app.command()
def serve(host: str = typer.Option("127.0.0.1", "--host"), port: int = typer.Option(8088, "--port")) -> None:
    """Serve /healthz and Prometheus-style /metrics for the stored runs."""
    from ragl.server import serve as run_server

    run_server(_store, host, port)


if __name__ == "__main__":
    app()
