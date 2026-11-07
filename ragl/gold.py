"""Gold labels: a question points at a document and a quoted span, never at a chunk.

For every corpus version the quote is re-located in the document text:
exact match first, then a whitespace/case/punctuation-normalised match,
then a fuzzy match. A question whose quote cannot be found, or whose fuzzy
match changed a number or lost the accepted answer, is flagged; it is never
silently dropped.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

import yaml

from ragl.hashing import sha256_text

SPLITS = ("main", "paraphrased", "holdout")


@dataclass(frozen=True)
class GoldSpan:
    doc_id: str
    quote: str
    grade: int = 1
    span_start: int | None = None  # hint used to pick between repeated occurrences


@dataclass(frozen=True)
class Question:
    question_id: str
    question: str
    split: str
    spans: tuple[GoldSpan, ...]
    answers: tuple[str, ...] = ()


@dataclass(frozen=True)
class GoldSet:
    questions: tuple[Question, ...]
    content_hash: str
    path: str = ""


@dataclass(frozen=True)
class ResolvedSpan:
    doc_id: str
    start: int
    end: int
    grade: int
    method: str  # exact | normalized | fuzzy
    similarity: float


@dataclass
class Resolution:
    question_id: str
    status: str  # resolved | partial | unresolvable
    spans: list[ResolvedSpan] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)


def load_gold(path: str | Path) -> GoldSet:
    """Read a YAML list of questions.

    Each entry has ``id``, ``question``, optional ``split`` (default main),
    optional ``answers`` (accepted short answers) and either ``gold`` (a list
    of ``{doc, quote, grade}``) or ``doc``/``quote`` at the top level.
    """
    raw_text = Path(path).read_text(encoding="utf-8")
    entries = yaml.safe_load(raw_text) or []
    if isinstance(entries, dict):
        entries = entries.get("questions", [])
    questions: list[Question] = []
    seen: set[str] = set()
    for e in entries:
        qid = str(e["id"])
        if qid in seen:
            raise ValueError(f"duplicate question id {qid!r}")
        seen.add(qid)
        split = e.get("split", "main")
        if split not in SPLITS:
            raise ValueError(f"{qid}: split must be one of {SPLITS}, got {split!r}")
        gold = e.get("gold") or [{"doc": e["doc"], "quote": e["quote"], "grade": e.get("grade", 1)}]
        spans = tuple(
            GoldSpan(str(g["doc"]), str(g["quote"]).strip(), int(g.get("grade", 1)), g.get("span_start"))
            for g in gold
        )
        questions.append(Question(qid, str(e["question"]), split, spans, tuple(str(a) for a in e.get("answers", []))))
    return GoldSet(tuple(questions), sha256_text(raw_text.replace("\r\n", "\n")), str(path))


# -- locating quotes ------------------------------------------------------

_PUNCT = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-", " ": " "})


def _normalize_with_map(text: str) -> tuple[str, list[int]]:
    """Casefolded text with whitespace runs collapsed and markdown table/emphasis
    markers dropped, plus a map from each normalised character to its offset."""
    out: list[str] = []
    index: list[int] = []
    pending_space = False
    for i, ch in enumerate(text):
        ch = unicodedata.normalize("NFKC", ch).translate(_PUNCT)
        if ch.isspace() or ch in "|*_`":
            pending_space = bool(out)
            continue
        if pending_space:
            out.append(" ")
            index.append(i)
            pending_space = False
        for c in ch.casefold():
            out.append(c)
            index.append(i)
    return "".join(out), index


def _normalize(text: str) -> str:
    return _normalize_with_map(text)[0]


_DIGITS = re.compile(r"\d+(?:[.,]\d+)*")


def _pick(starts: list[int], hint: int | None) -> int:
    return min(starts, key=lambda s: abs(s - hint)) if hint is not None else starts[0]


def _all_occurrences(haystack: str, needle: str) -> list[int]:
    out, i = [], haystack.find(needle)
    while i != -1:
        out.append(i)
        i = haystack.find(needle, i + 1)
    return out


def _fuzzy(norm_text: str, norm_quote: str) -> tuple[int, int, float] | None:
    """Best (start, end, ratio) window of norm_text against norm_quote."""
    n = len(norm_quote)
    if n == 0 or not norm_text:
        return None
    step = max(1, n // 8)
    best = (0, min(n, len(norm_text)), 0.0)
    for start in range(0, max(1, len(norm_text) - n // 2), step):
        window = norm_text[start:start + n]
        sm = SequenceMatcher(None, window, norm_quote, autojunk=False)
        if sm.real_quick_ratio() <= best[2] or sm.quick_ratio() <= best[2]:
            continue
        ratio = sm.ratio()
        if ratio > best[2]:
            best = (start, start + len(window), ratio)
    # Refine both edges around the best window.
    start, end, ratio = best
    for _ in range(2):
        for delta in range(-step, step + 1):
            for s, e in ((start + delta, end), (start, end + delta)):
                if 0 <= s < e <= len(norm_text):
                    r = SequenceMatcher(None, norm_text[s:e], norm_quote, autojunk=False).ratio()
                    if r > ratio:
                        start, end, ratio = s, e, r
    return start, end, ratio


def locate(text: str, span: GoldSpan, fuzzy_threshold: float = 0.85) -> tuple[int, int, str, float] | None:
    """(start, end, method, similarity) of the quote in ``text``, or None."""
    exact = _all_occurrences(text, span.quote)
    if exact:
        start = _pick(exact, span.span_start)
        return start, start + len(span.quote), "exact", 1.0

    norm_text, index = _normalize_with_map(text)
    norm_quote = _normalize(span.quote)
    if not norm_quote:
        return None
    hits = _all_occurrences(norm_text, norm_quote)
    if hits:
        starts = [index[h] for h in hits]
        start = _pick(starts, span.span_start)
        h = hits[starts.index(start)]
        return start, index[h + len(norm_quote) - 1] + 1, "normalized", 1.0

    found = _fuzzy(norm_text, norm_quote)
    if found and found[2] >= fuzzy_threshold:
        s, e, ratio = found
        return index[s], index[e - 1] + 1, "fuzzy", ratio
    return None


def _answer_present(span_text: str, answers: tuple[str, ...]) -> bool:
    norm = _normalize(span_text)
    return any(_normalize(a) in norm for a in answers)


def resolve(question: Question, docs: dict[str, str], fuzzy_threshold: float = 0.85) -> Resolution:
    resolution = Resolution(question.question_id, "resolved")
    for span in question.spans:
        text = docs.get(span.doc_id)
        if text is None:
            resolution.problems.append(f"document {span.doc_id!r} is not in this corpus version")
            continue
        found = locate(text, span, fuzzy_threshold)
        if found is None:
            resolution.problems.append(f"quote not found in {span.doc_id}: {span.quote[:60]!r}")
            continue
        start, end, method, similarity = found
        if method == "fuzzy":
            # A fuzzy match that changed a number, or no longer contains an accepted
            # answer, means the ground truth itself moved; do not paper over it.
            matched = text[start:end]
            if _DIGITS.findall(_normalize(matched)) != _DIGITS.findall(_normalize(span.quote)):
                resolution.problems.append(f"ground truth changed in {span.doc_id}: numbers differ from the labeled quote")
                continue
            if question.answers and not _answer_present(matched, question.answers):
                resolution.problems.append(f"ground truth changed in {span.doc_id}: accepted answer no longer in span")
                continue
        resolution.spans.append(ResolvedSpan(span.doc_id, start, end, span.grade, method, round(similarity, 4)))

    if not resolution.spans:
        resolution.status = "unresolvable"
    elif resolution.problems:
        resolution.status = "partial"
    return resolution


def resolve_all(gold: GoldSet, docs: dict[str, str], fuzzy_threshold: float = 0.85) -> dict[str, Resolution]:
    return {q.question_id: resolve(q, docs, fuzzy_threshold) for q in gold.questions}
