import json
import textwrap

import pytest

from helpers import write_corpus
from ragl import pipeline
from ragl.runner import execute, load_config

FILES = {
    "leave.md": "Annual leave is 25 days per year. Sick leave is ten days. Parental leave is sixteen weeks.",
    "expenses.md": "Submit expense claims within 30 days of purchase. Receipts are required above 25 euros.",
    "security.md": "Laptops must use full disk encryption. Report phishing emails to the security team.",
}
GOLD = textwrap.dedent("""
    - id: leave
      question: How many days of annual leave do I get?
      doc: leave.md
      quote: Annual leave is 25 days per year.
      answers: ["25 days"]
    - id: expenses
      question: When must expense claims be submitted?
      doc: expenses.md
      quote: Submit expense claims within 30 days of purchase.
      answers: ["30 days"]
    - id: phishing
      question: Who do I tell about phishing emails?
      split: paraphrased
      doc: security.md
      quote: Report phishing emails to the security team.
      answers: ["security team"]
    - id: gone
      question: Is there a sabbatical?
      doc: leave.md
      quote: Sabbaticals are offered after ten years.
""")


@pytest.fixture
def lab(store, tmp_path):
    corpus = write_corpus(tmp_path / "v1", FILES)
    (tmp_path / "gold.yaml").write_text(GOLD, encoding="utf-8")
    pipeline.build(store, corpus, "v1", "fixed", {"size": 60, "overlap": 0}, "hashing:128")
    return store, tmp_path


def config(tmp_path, **extra):
    raw = {
        "name": "t",
        "corpus": "v1",
        "chunker": {"name": "fixed", "params": {"size": 60, "overlap": 0}},
        "retriever": {"type": "bm25"},
        "gold": "gold.yaml",
        "k": 2,
        "bootstrap_resamples": 500,
        **extra,
    }
    return load_config(raw, base_dir=tmp_path)


def test_identical_inputs_give_identical_result_hash(lab):
    store, tmp = lab
    for retriever in ({"type": "bm25"}, {"type": "dense", "embedder": "hashing:128"}, {"type": "hybrid", "members": ["bm25", {"type": "dense", "embedder": "hashing:128"}]}):
        first = execute(store, config(tmp, retriever=retriever))
        second = execute(store, config(tmp, retriever=retriever))
        assert first.run["result_hash"] == second.run["result_hash"]
        assert first.run["config_hash"] == second.run["config_hash"]
        assert first.run_id != second.run_id


def test_config_hash_tracks_every_input(lab):
    store, tmp = lab
    base = execute(store, config(tmp)).run["config_hash"]
    assert execute(store, config(tmp, k=3)).run["config_hash"] != base
    assert execute(store, config(tmp, relevance_threshold=0.75)).run["config_hash"] != base
    # Renaming a run does not change what it measures.
    assert execute(store, config(tmp, name="renamed")).run["config_hash"] == base
    (tmp / "gold.yaml").write_text(GOLD.replace("ten years", "twelve years"), encoding="utf-8")
    assert execute(store, config(tmp)).run["config_hash"] != base


def test_unresolvable_question_is_listed_not_scored(lab):
    store, tmp = lab
    out = execute(store, config(tmp))
    counts = out.run["metrics"]["counts"]
    assert counts == {**counts, "questions": 4, "scored": 3, "unresolvable": 1}
    gone = next(r for r in out.results if r["question_id"] == "gone")
    assert gone["status"] == "unresolvable" and gone["scores"]["recall"] is None
    assert "not found" in gone["detail"]["problems"][0]
    assert set(out.run["metrics"]["splits"]) == {"main", "paraphrased"}


def test_attribution_with_answers_file(lab):
    store, tmp = lab
    answers = [
        {"question_id": "leave", "answer": "You get 25 days."},          # retrieved + right -> ok
        {"question_id": "expenses", "answer": "Within a week."},          # retrieved + wrong -> generation
        {"question_id": "phishing", "answer": "Tell the security team."},
    ]
    (tmp / "answers.jsonl").write_text("\n".join(json.dumps(a) for a in answers), encoding="utf-8")
    out = execute(store, config(tmp, generator={"type": "file", "path": "answers.jsonl"}, k=1))
    by_id = {r["question_id"]: r["detail"]["attribution"] for r in out.results}
    assert by_id["leave"] == "ok"
    assert by_id["expenses"] == "generation"
    assert by_id["gone"] == "unresolvable"


def test_stored_run_round_trips(lab):
    store, tmp = lab
    out = execute(store, config(tmp))
    stored = store.get_run(out.run_id)
    assert stored["result_hash"] == out.run["result_hash"]
    assert store.get_run("t")["id"] == out.run_id
    assert [r["question_id"] for r in store.run_results(out.run_id)] == ["expenses", "gone", "leave", "phishing"]
    assert stored["environment"]["python"] and stored["environment"]["gold_hash"]
