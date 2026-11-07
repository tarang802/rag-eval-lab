import textwrap

import pytest

from ragl.gold import GoldSpan, Question, load_gold, locate, resolve

DOC = (
    "Annual leave\n\nFull-time employees receive 25 days of paid annual leave per year.\n"
    "Requests must be approved by your manager.\n\n"
    "| Tenure | Days |\n|---|---|\n| 0-2 years | 20 |\n| 3+ years | 25 |\n\n"
    "Requests must be approved by your manager."
)


def q(quote, doc="leave.md", answers=(), span_start=None):
    return Question("q1", "?", "main", (GoldSpan(doc, quote, 1, span_start),), tuple(answers))


def test_exact_match_and_repeated_quote_uses_hint():
    quote = "Requests must be approved by your manager."
    first, last = DOC.index(quote), DOC.rindex(quote)
    assert locate(DOC, GoldSpan("leave.md", quote))[:3] == (first, first + len(quote), "exact")
    assert locate(DOC, GoldSpan("leave.md", quote, span_start=last - 3))[0] == last


def test_normalized_match_survives_reflow_and_case():
    quote = "full-time EMPLOYEES receive\n25 days   of paid annual leave"
    start, end, method, _ = locate(DOC, GoldSpan("leave.md", quote))
    assert method == "normalized"
    assert DOC[start:end] == "Full-time employees receive 25 days of paid annual leave"


def test_normalized_match_ignores_table_pipes():
    start, end, method, _ = locate(DOC, GoldSpan("leave.md", "0-2 years 20"))
    assert method == "normalized"
    assert DOC[start:end] == "0-2 years | 20"


def test_fuzzy_match_tolerates_small_rewording():
    edited = DOC.replace("Full-time employees receive", "All full-time employees will receive")
    r = resolve(q("Full-time employees receive 25 days of paid annual leave per year."), {"leave.md": edited})
    assert r.status == "resolved" and r.spans[0].method == "fuzzy"
    assert "25 days of paid annual leave per year." in edited[r.spans[0].start:r.spans[0].end]


def test_changed_number_is_flagged_as_ground_truth_change():
    edited = DOC.replace("25 days of paid", "30 days of paid")
    r = resolve(q("Full-time employees receive 25 days of paid annual leave per year."), {"leave.md": edited})
    assert r.status == "unresolvable"
    assert "ground truth changed" in r.problems[0]


def test_lost_answer_is_flagged_even_without_numbers():
    doc = "Leave requests are approved by your manager in the HR portal."
    edited = "Leave requests are approved by your director in the HR portal."
    question = q("Leave requests are approved by your manager in the HR portal.", answers=["manager"])
    assert resolve(question, {"leave.md": doc}).status == "resolved"
    r = resolve(question, {"leave.md": edited})
    assert r.status == "unresolvable" and "accepted answer" in r.problems[0]


def test_deleted_quote_and_missing_document_are_flagged_not_dropped():
    r = resolve(q("Sabbaticals are available after ten years of service."), {"leave.md": DOC})
    assert r.status == "unresolvable" and "not found" in r.problems[0]
    r = resolve(q("anything", doc="gone.md"), {"leave.md": DOC})
    assert r.status == "unresolvable" and "not in this corpus version" in r.problems[0]


def test_partial_when_some_spans_resolve():
    question = Question(
        "q2", "?", "main",
        (GoldSpan("leave.md", "Requests must be approved by your manager."), GoldSpan("leave.md", "Sabbaticals exist.")),
    )
    r = resolve(question, {"leave.md": DOC})
    assert r.status == "partial" and len(r.spans) == 1


def test_load_gold_shorthand_and_validation(tmp_path):
    path = tmp_path / "gold.yaml"
    path.write_text(textwrap.dedent("""
        - id: a
          question: How many days?
          doc: leave.md
          quote: 25 days
          answers: ["25 days"]
        - id: b
          question: Who approves?
          split: paraphrased
          gold:
            - {doc: leave.md, quote: your manager, grade: 2}
    """), encoding="utf-8")
    gold = load_gold(path)
    assert [x.question_id for x in gold.questions] == ["a", "b"]
    assert gold.questions[1].spans[0].grade == 2 and gold.questions[1].split == "paraphrased"

    path.write_text("- {id: a, question: x, doc: d, quote: y, split: train}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_gold(path)
