from ragl.corpus import load_directory
from ragl.datasets import sentence_around, squad_subset, write_subset
from ragl.gold import load_gold, resolve_all

P1 = "The Rhine is a river. It begins in the Swiss Alps and flows north. It empties into the North Sea."
P2 = "Cologne is the largest city on the Rhine. The river is 1,230 km long."
SQUAD = {
    "data": [
        {
            "title": "Rhine River",
            "paragraphs": [
                {
                    "context": P1,
                    "qas": [
                        {"id": "q1", "question": "Where does the Rhine begin?", "answers": [{"text": "Swiss Alps", "answer_start": P1.index("Swiss Alps")}]},
                        {"id": "bad", "question": "Broken offsets?", "answers": [{"text": "Swiss Alps", "answer_start": 3}]},
                    ],
                },
                {
                    "context": P2,
                    "qas": [
                        {"id": "q2", "question": "How long is the Rhine?", "answers": [{"text": "1,230 km", "answer_start": P2.index("1,230 km")}, {"text": "1,230", "answer_start": P2.index("1,230")}]},
                    ],
                },
            ],
        }
    ]
}


def test_sentence_around_picks_the_containing_sentence():
    start = P1.index("Swiss Alps")
    s, e = sentence_around(P1, start, start + len("Swiss Alps"))
    assert P1[s:e] == "It begins in the Swiss Alps and flows north."
    s, e = sentence_around(P1, 4, 9)
    assert P1[s:e] == "The Rhine is a river."
    last = P1.index("North Sea")
    s, e = sentence_around(P1, last, last + 9)
    assert P1[s:e] == "It empties into the North Sea."


def test_subset_round_trips_through_the_lab(tmp_path):
    docs, gold = squad_subset(SQUAD, articles=1, questions=10)
    assert list(docs) == ["rhine-river.md"]
    assert [g["id"] for g in gold] == ["squad-q1", "squad-q2"]  # the entry with broken offsets is skipped
    assert gold[1]["answers"] == ["1,230", "1,230 km"]

    out = write_subset(docs, gold, tmp_path / "squad")
    snapshot = load_directory(out / "corpus")
    text = snapshot.by_id()["rhine-river.md"].text
    resolutions = resolve_all(load_gold(out / "gold.yaml"), {"rhine-river.md": text})
    for res in resolutions.values():
        assert res.status == "resolved" and res.spans[0].method == "exact"
    span = resolutions["squad-q2"].spans[0]
    assert text[span.start:span.end] == "The river is 1,230 km long."
    assert span.start == gold[1]["gold"][0]["span_start"]


def test_subset_is_deterministic_and_capped():
    a = squad_subset(SQUAD, articles=1, questions=1, seed=3)
    b = squad_subset(SQUAD, articles=1, questions=1, seed=3)
    assert a == b and len(a[1]) == 1
