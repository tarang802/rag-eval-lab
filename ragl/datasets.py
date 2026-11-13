"""Convert public QA datasets into a corpus directory plus a gold file.

SQuAD v1.1 (Rajpurkar et al., 2016, CC BY-SA 4.0) labels each question with
a character-offset answer span inside a Wikipedia paragraph, which maps
directly onto span-based gold labels: the gold quote is the sentence that
contains the answer.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

import yaml

SQUAD_DEV_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json"
_SENTENCE_END = re.compile(r"[.!?][\"')\]]*\s+(?=[A-Z0-9\"'(\[])")


def sentence_around(text: str, start: int, end: int) -> tuple[int, int]:
    """Offsets of the sentence(s) of ``text`` that contain [start, end)."""
    s = 0
    for m in _SENTENCE_END.finditer(text, 0, start):
        s = m.end()
    m = _SENTENCE_END.search(text, max(end - 1, s))
    e = m.start() + 1 if m else len(text)
    while s < e and text[s].isspace():
        s += 1
    return s, max(e, end)


def _slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-") or "article"


def squad_subset(squad: dict, articles: int = 20, questions: int = 300, seed: int = 0) -> tuple[dict[str, str], list[dict]]:
    """(documents, gold entries) for the first ``articles`` articles.

    One document per article (paragraphs joined by blank lines). Questions
    are sampled without replacement with a fixed seed, spread evenly over the
    articles. All questions go in the ``main`` split: SQuAD questions were
    written by people looking at the paragraph, so they share its wording.
    """
    rng = random.Random(seed)
    docs: dict[str, str] = {}
    per_article: list[list[dict]] = []
    for article in squad["data"][:articles]:
        doc_id = f"{_slug(article['title'])}.md"
        parts: list[str] = []
        offset = 0
        entries: list[dict] = []
        for para in article["paragraphs"]:
            context = para["context"].replace("\r\n", "\n").replace("\r", "\n")
            if context != para["context"]:
                continue  # offsets would shift; skip the rare paragraph with carriage returns
            for qa in para["qas"]:
                if not qa["answers"]:
                    continue
                answer = qa["answers"][0]
                a_start = answer["answer_start"]
                a_end = a_start + len(answer["text"])
                if context[a_start:a_end] != answer["text"]:
                    continue
                s, e = sentence_around(context, a_start, a_end)
                entries.append(
                    {
                        "id": f"squad-{qa['id']}",
                        "question": qa["question"].strip(),
                        "answers": sorted({a["text"] for a in qa["answers"]}),
                        "gold": [{"doc": doc_id, "quote": context[s:e], "span_start": offset + s}],
                    }
                )
            parts.append(context)
            offset += len(context) + 2
        docs[doc_id] = "\n\n".join(parts)
        rng.shuffle(entries)
        per_article.append(entries)

    gold: list[dict] = []
    while len(gold) < questions and any(per_article):
        for entries in per_article:
            if entries and len(gold) < questions:
                gold.append(entries.pop())
    return docs, sorted(gold, key=lambda g: g["id"])


def write_subset(docs: dict[str, str], gold: list[dict], out_dir: str | Path) -> Path:
    out = Path(out_dir)
    corpus = out / "corpus"
    corpus.mkdir(parents=True, exist_ok=True)
    for doc_id, text in docs.items():
        (corpus / doc_id).write_bytes(text.encode("utf-8"))
    (out / "gold.yaml").write_bytes(yaml.safe_dump(gold, sort_keys=False, allow_unicode=True, width=10_000).encode("utf-8"))
    return out


def load_squad(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
