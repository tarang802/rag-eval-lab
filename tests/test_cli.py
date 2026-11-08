from pathlib import Path

from typer.testing import CliRunner

from ragl.cli import app

EXAMPLES = Path(__file__).resolve().parent.parent / "examples" / "handbook"


def test_end_to_end_on_example_corpus(tmp_path):
    runner = CliRunner()
    db = ["--db", str(tmp_path / "ragl.db")]

    def ok(*args):
        result = runner.invoke(app, [*db, *args])
        assert result.exit_code == 0, result.output
        return result.output

    fixed = ["--chunker", "fixed", "--param", "size=400", "--param", "overlap=50"]
    ok("build", str(EXAMPLES / "v1"), "--label", "v1", *fixed)
    ok("build", str(EXAMPLES / "v2"), "--label", "v2", *fixed)
    out = ok("eval", "--config", str(EXAMPLES / "runs" / "bm25-v1.yaml"))
    assert "result_hash" in out
    out = ok("eval", "--config", str(EXAMPLES / "runs" / "bm25-v2.yaml"))
    assert "2 question(s) unresolvable" in out

    resolve = ok("resolve", "--corpus", "v2", "--gold", str(EXAMPLES / "gold.yaml"))
    assert "leave-carry-over" in resolve and "leave-volunteering" in resolve and "exp-receipt" in resolve

    diff = ok("diff", "bm25-v1", "bm25-v2")
    assert "ground truth changed" in diff and "95% CI" in diff

    report_path = tmp_path / "report.md"
    ok("report", "--diff", "bm25-v1:bm25-v2", "--out", str(report_path))
    assert report_path.read_text(encoding="utf-8").startswith("# rag-eval-lab report")

    # No metric regresses beyond its interval between v1 and v2 with BM25.
    assert "gate passed" in ok("gate", "--baseline", "bm25-v1", "--candidate", "bm25-v2")


def test_gate_fails_on_a_real_regression(tmp_path):
    runner = CliRunner()
    db = ["--db", str(tmp_path / "ragl.db")]

    def ok(*args):
        result = runner.invoke(app, [*db, *args])
        assert result.exit_code == 0, result.output

    ok("build", str(EXAMPLES / "v1"), "--label", "v1", "--chunker", "fixed", "--param", "size=400", "--param", "overlap=50")
    ok("chunk", "--corpus", "v1", "--chunker", "fixed", "--param", "size=60", "--param", "overlap=0")
    ok("index", "--chunk-set", "2")
    ok("eval", "--config", str(EXAMPLES / "runs" / "bm25-v1.yaml"))
    # 60-character chunks can almost never contain a whole quote, and a threshold
    # of 1.0 demands exactly that: recall collapses far beyond any interval.
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "name: bad\ncorpus: v1\nchunker: {name: fixed, params: {size: 60, overlap: 0}}\n"
        f"retriever: {{type: bm25}}\ngold: {(EXAMPLES / 'gold.yaml').as_posix()}\nk: 3\nseed: 13\nrelevance_threshold: 1.0\n",
        encoding="utf-8",
    )
    ok("eval", "--config", str(bad))
    result = runner.invoke(app, [*db, "gate", "--baseline", "bm25-v1", "--candidate", "bad"])
    assert result.exit_code == 1, result.output
    assert "GATE FAILED: recall regressed" in result.output
    assert "different relevance thresholds" in result.output
