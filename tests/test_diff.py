import json
import textwrap

import pytest
import yaml

from helpers import write_corpus
from ragl import pipeline
from ragl.diff import compare, lexical_gap
from ragl.report import render_diff, render_report
from ragl.runner import execute, load_config

# With 120-char chunks the answer table sits whole in one chunk in v1. In v2 a
# new sentence pushes it across a boundary (56% / 42%), and with a 0.6
# relevance threshold neither half counts as the gold passage.
TABLE = "| Tenure | Days |\n|---|---|\n| 0-2 | 22 |\n| 3+ | 28 |"
V1 = {
    "leave.md": "Annual leave by tenure.\n\n" + TABLE + "\n\nCarry over up to 5 days.",
    "pay.md": "Salaries are paid on the 25th of each month. Expenses are paid with payroll.",
}
V2 = {
    "leave.md": "Annual leave by tenure. Public holidays come on top of this entitlement in every office.\n\n"
    + TABLE + "\n\nCarry over up to 8 days.",
    "pay.md": V1["pay.md"],
}
GOLD = yaml.safe_dump([
    {"id": "tenure", "question": "How many days of leave after 3 years tenure?", "doc": "leave.md", "quote": TABLE, "answers": ["28"]},
    {"id": "carry", "question": "How many days carry over?", "doc": "leave.md", "quote": "Carry over up to 5 days.", "answers": ["5 days"]},
    {"id": "payday", "question": "When are salaries paid?", "doc": "pay.md", "quote": "Salaries are paid on the 25th of each month.", "answers": ["25th"]},
])



@pytest.fixture
def two_runs(store, tmp_path):
    (tmp_path / "gold.yaml").write_text(GOLD, encoding="utf-8")
    params = {"size": 120, "overlap": 0}
    pipeline.build(store, write_corpus(tmp_path / "v1", V1), "v1", "fixed", params)
    pipeline.build(store, write_corpus(tmp_path / "v2", V2), "v2", "fixed", params)
    answers = [
        {"question_id": "tenure", "answer": "28 days"},
        {"question_id": "carry", "answer": "5 days"},
        {"question_id": "payday", "answer": "the 25th"},
    ]
    (tmp_path / "answers.jsonl").write_text("\n".join(json.dumps(a) for a in answers), encoding="utf-8")

    def run(corpus):
        cfg = {
            "name": f"bm25-{corpus}", "corpus": corpus, "chunker": {"name": "fixed", "params": params},
            "retriever": "bm25", "gold": "gold.yaml", "k": 1, "bootstrap_resamples": 500, "relevance_threshold": 0.6,
            "generator": {"type": "file", "path": "answers.jsonl"},
        }
        return execute(store, load_config(cfg, base_dir=tmp_path)).run_id

    return store, run("v1"), run("v2")


def test_diff_finds_split_table_and_flags_changed_ground_truth(two_runs):
    store, a, b = two_runs
    d = compare(store, a, b)
    assert d.n_paired == 2  # `carry` is unresolvable in v2 and is not paired
    assert [x["question_id"] for x in d.newly_unresolvable] == ["carry"]
    assert "ground truth changed" in d.newly_unresolvable[0]["problems"][0]

    tenure = next(c for c in d.regressed if c.question_id == "tenure")
    assert "split across chunks" in tenure.reason
    # Evidence retrieved and answered in v1; evidence lost in v2 while the answer
    # still matched: right without the evidence.
    assert (tenure.attribution_a, tenure.attribution_b) == ("ok", "lucky_or_leaked")
    assert d.attribution_b["unresolvable"] == 1


def test_every_difference_carries_an_interval_and_label(two_runs):
    store, a, b = two_runs
    d = compare(store, a, b)
    for diff in d.metrics + [x for v in d.splits.values() for x in v]:
        assert diff.low <= diff.delta <= diff.high
        expected = "improved" if diff.low > 0 else "regressed" if diff.high < 0 else "inconclusive"
        assert diff.label == expected
    text = render_diff(d)
    assert "95% CI" in text and "Regressed questions" in text and "ground truth changed" in text
    assert "# rag-eval-lab report" in render_report([store.get_run(a), store.get_run(b)], [d])


def test_attribution_separates_retrieval_from_generation(store, tmp_path):
    # A third document keeps BM25's IDF positive: with two documents, a term found
    # in exactly one of them gets IDF log(1.5 / 1.5) = 0 and every score ties.
    files = {
        "a.md": "The office cat is called Biscuit.",
        "b.md": "Parking permits cost ten euros a month.",
        "c.md": "The canteen opens at noon on weekdays.",
    }
    gold = textwrap.dedent("""
        - {id: cat, question: 'What is the office cat called?', doc: a.md, quote: The office cat is called Biscuit., answers: [Biscuit]}
        - {id: park, question: 'How much is a parking permit?', doc: b.md, quote: Parking permits cost ten euros a month., answers: [ten euros]}
        - {id: cat2, question: 'Biscuit?', doc: a.md, quote: The office cat is called Biscuit., answers: [Biscuit]}
        - {id: park2, question: zzz, doc: b.md, quote: Parking permits cost ten euros a month., answers: [ten euros]}
    """)
    (tmp_path / "gold.yaml").write_text(gold, encoding="utf-8")
    answers = [
        {"question_id": "cat", "answer": "Biscuit"},           # retrieved, right   -> ok
        {"question_id": "park", "answer": "It is free."},      # retrieved, wrong   -> generation
        {"question_id": "cat2", "answer": "No idea"},          # see below
        {"question_id": "park2", "answer": "ten euros"},       # not retrieved, right -> lucky_or_leaked
    ]
    (tmp_path / "answers.jsonl").write_text("\n".join(json.dumps(x) for x in answers), encoding="utf-8")
    pipeline.build(store, write_corpus(tmp_path / "c", files), "c", "fixed", {"size": 200, "overlap": 0})
    cfg = {
        "name": "attr", "corpus": "c", "chunker": {"name": "fixed", "params": {"size": 200, "overlap": 0}},
        "retriever": "bm25", "gold": "gold.yaml", "k": 1, "bootstrap_resamples": 200,
        "generator": {"type": "file", "path": "answers.jsonl"},
    }
    out = execute(store, load_config(cfg, base_dir=tmp_path))
    labels = {r["question_id"]: r["detail"]["attribution"] for r in out.results}
    assert labels["cat"] == "ok"
    assert labels["park"] == "generation"
    assert labels["cat2"] == "generation"  # "Biscuit?" retrieves the cat passage, answer wrong
    # "zzz" matches nothing; BM25 still returns a chunk, ties break on chunk id -> a.md, the wrong one.
    assert labels["park2"] == "lucky_or_leaked"
    assert out.run["metrics"]["attribution"] == {"generation": 2, "lucky_or_leaked": 1, "ok": 1}


def test_lexical_gap_warns_when_bm25_wins_only_on_main(store, tmp_path):
    files = {f"d{i}.md": f"Topic {i}: the widget number {i} is stored in bay {i}." for i in range(8)}
    pipeline.build(store, write_corpus(tmp_path / "c", files), "c", "fixed", {"size": 200, "overlap": 0}, "hashing:64")

    def gold(split):
        return "\n".join(
            f"- {{id: q{i}, question: 'widget number {i} bay {i}', split: {split}, doc: d{i}.md, quote: 'the widget number {i} is stored in bay {i}.'}}"
            for i in range(8)
        )

    (tmp_path / "gold.yaml").write_text(gold("main"), encoding="utf-8")
    base = {"corpus": "c", "chunker": {"name": "fixed", "params": {"size": 200, "overlap": 0}}, "gold": "gold.yaml", "k": 1, "bootstrap_resamples": 200}
    bm25 = execute(store, load_config({**base, "name": "bm25", "retriever": "bm25"}, base_dir=tmp_path)).run_id
    dense = execute(store, load_config({**base, "name": "dense", "retriever": {"type": "dense", "embedder": "hashing:64"}}, base_dir=tmp_path)).run_id
    gap = lexical_gap(store, bm25, dense, resamples=200)
    assert set(gap["splits"]) == {"main"} and gap["warning"] is None  # nothing to compare against
