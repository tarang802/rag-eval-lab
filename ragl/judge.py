"""Audit an LLM judge before trusting it.

Every pair of answers is judged twice, once in each order. A judge that
prefers whichever answer it reads first flips its verdict when the order is
swapped; the flip rate measures that. Verdicts are then compared with human
labels using Cohen's kappa. Every judge call is cached by (model, prompt
hash, inputs) and written as soon as it returns, so an interrupted audit
resumes without repeating calls.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import httpx
import numpy as np

from ragl.embed import ollama_digest
from ragl.hashing import hash_obj, sha256_text
from ragl.stats import wilson
from ragl.store import Store

VERDICTS = ("first", "second", "tie")

PROMPT = """You are grading answers to a question about company documents.

Question: {question}

Answer 1:
{first}

Answer 2:
{second}

Which answer is more correct and complete? Reply with exactly one of: 1, 2, tie."""


class Judge(Protocol):
    @property
    def model(self) -> str: ...

    @property
    def prompt_hash(self) -> str: ...

    def judge(self, question: str, first: str, second: str) -> tuple[str, str]:
        """(verdict in VERDICTS, raw model output)."""
        ...


def parse_verdict(raw: str) -> str:
    text = raw.strip().lower()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if re.fullmatch(r"\W*tie\W*", text) or text.startswith("tie"):
        return "tie"
    match = re.search(r"\b([12])\b", text)
    if match:
        return "first" if match.group(1) == "1" else "second"
    raise ValueError(f"unparseable judge verdict: {raw[:80]!r}")


class OllamaJudge:
    def __init__(self, model: str = "llama3.2:3b", base_url: str = "http://localhost:11434", seed: int = 0, timeout: float = 300.0, prompt: str = PROMPT):
        self._model = model
        self.base_url = base_url.rstrip("/")
        self.seed = seed
        self.prompt = prompt
        self.client = httpx.Client(timeout=timeout)
        self._digest: str | None = None

    @property
    def model(self) -> str:
        if self._digest is None:
            self._digest = ollama_digest(self.client, self.base_url, self._model)
        return f"ollama:{self._model}@{self._digest[:12]}"

    @property
    def prompt_hash(self) -> str:
        return sha256_text(self.prompt + f"|seed={self.seed}|temperature=0")

    def judge(self, question: str, first: str, second: str) -> tuple[str, str]:
        resp = self.client.post(
            f"{self.base_url}/api/generate",
            json={
                "model": self._model,
                "prompt": self.prompt.format(question=question, first=first, second=second),
                "stream": False,
                "options": {"temperature": 0, "seed": self.seed, "num_predict": 16},
            },
        )
        raw = resp.raise_for_status().json()["response"]
        return parse_verdict(raw), raw


class CachedJudge:
    """Wraps a judge so each distinct (model, prompt, inputs) is called at most once."""

    def __init__(self, inner: Judge, store: Store):
        self.inner = inner
        self.store = store
        self.calls_made = 0
        self.calls_cached = 0

    def key(self, question: str, first: str, second: str) -> str:
        return hash_obj([self.inner.model, self.inner.prompt_hash, question, first, second])

    def judge(self, question: str, first: str, second: str) -> str:
        key = self.key(question, first, second)
        cached = self.store.judge_cache_get(key)
        if cached is not None:
            self.calls_cached += 1
            return cached[0]
        verdict, raw = self.inner.judge(question, first, second)
        if verdict not in VERDICTS:
            raise ValueError(f"judge returned {verdict!r}")
        self.store.judge_cache_put(key, self.inner.model, self.inner.prompt_hash, verdict, raw)
        self.calls_made += 1
        return verdict


@dataclass(frozen=True)
class Pair:
    pair_id: str
    question_id: str
    question: str
    a_id: str
    a_text: str
    b_id: str
    b_text: str


def load_pairs(path: str | Path) -> list[Pair]:
    """JSONL: ``{"pair_id", "question_id", "question", "answers": [{"id", "text"}, {"id", "text"}]}``."""
    pairs = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        a, b = row["answers"]
        pairs.append(Pair(str(row.get("pair_id", row["question_id"])), str(row["question_id"]), row["question"], str(a["id"]), a["text"], str(b["id"]), b["text"]))
    return pairs


def load_human_labels(path: str | Path) -> dict[tuple[str, str], float]:
    """JSONL: ``{"question_id", "answer_id", "label"}``; label is a number, higher is better."""
    labels = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            labels[(str(row["question_id"]), str(row["answer_id"]))] = float(row["label"])
    return labels


def cohen_kappa(x: list[str], y: list[str]) -> float:
    """kappa = (p_o - p_e) / (1 - p_e) over paired categorical labels."""
    if len(x) != len(y) or not x:
        raise ValueError("kappa needs two equal-length, non-empty label lists")
    n = len(x)
    categories = sorted(set(x) | set(y))
    p_o = sum(a == b for a, b in zip(x, y)) / n
    p_e = sum((x.count(c) / n) * (y.count(c) / n) for c in categories)
    if p_e == 1.0:
        return 1.0 if p_o == 1.0 else 0.0
    return (p_o - p_e) / (1 - p_e)


def _bootstrap_kappa(x: list[str], y: list[str], resamples: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(x)
    values = []
    for _ in range(resamples):
        idx = rng.integers(0, n, n)
        values.append(cohen_kappa([x[i] for i in idx], [y[i] for i in idx]))
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def audit(
    store: Store,
    judge: Judge,
    pairs: list[Pair],
    human_labels: dict[tuple[str, str], float] | None = None,
    judge_run_id: str | None = None,
    resamples: int = 2000,
    seed: int = 0,
    min_human_pairs: int = 50,
) -> dict:
    """Judge every pair in both orders and report flip rate, position bias and human agreement.

    Verdicts are mapped back to answer ids: ``a`` (the pair's first listed
    answer), ``b`` or ``tie``. A pair whose two orders disagree is
    ``inconsistent``, and for agreement with humans it counts as ``tie``:
    the judge did not commit to either answer.
    """
    if not pairs:
        raise ValueError("no pairs to judge")
    cached = CachedJudge(judge, store)
    judge_run_id = judge_run_id or hash_obj([judge.model, judge.prompt_hash, [p.pair_id for p in pairs]])[:12]
    flips = 0
    first_wins = decisive = 0
    consistent: dict[str, str] = {}
    for p in pairs:
        ab = cached.judge(p.question, p.a_text, p.b_text)
        ba = cached.judge(p.question, p.b_text, p.a_text)
        store.save_judgment(judge_run_id, p.pair_id, p.question_id, p.a_id, p.b_id, "ab", ab)
        store.save_judgment(judge_run_id, p.pair_id, p.question_id, p.a_id, p.b_id, "ba", ba)
        winner_ab = {"first": "a", "second": "b", "tie": "tie"}[ab]
        winner_ba = {"first": "b", "second": "a", "tie": "tie"}[ba]
        for verdict in (ab, ba):
            if verdict != "tie":
                decisive += 1
                first_wins += verdict == "first"
        if winner_ab != winner_ba:
            flips += 1
            consistent[p.pair_id] = "inconsistent"
        else:
            consistent[p.pair_id] = winner_ab

    result: dict = {
        "judge_run_id": judge_run_id,
        "judge": judge.model,
        "prompt_hash": judge.prompt_hash,
        "pairs": len(pairs),
        "flip_rate": wilson(flips, len(pairs)).as_dict(),
        "first_position_share": first_wins / decisive if decisive else float("nan"),
        "verdicts": {v: sum(1 for c in consistent.values() if c == v) for v in ("a", "b", "tie", "inconsistent")},
        "calls_made": cached.calls_made,
        "calls_cached": cached.calls_cached,
        "human_agreement": None,
    }

    if human_labels:
        judge_labels, human = [], []
        for p in pairs:
            ha, hb = human_labels.get((p.question_id, p.a_id)), human_labels.get((p.question_id, p.b_id))
            if ha is None or hb is None:
                continue
            human.append("a" if ha > hb else "b" if hb > ha else "tie")
            v = consistent[p.pair_id]
            judge_labels.append("tie" if v == "inconsistent" else v)
        if judge_labels:
            kappa = cohen_kappa(judge_labels, human)
            low, high = _bootstrap_kappa(judge_labels, human, resamples, seed)
            n = len(judge_labels)
            result["human_agreement"] = {
                "n": n,
                "raw_agreement": sum(a == b for a, b in zip(judge_labels, human)) / n,
                "kappa": {"estimate": kappa, "low": low, "high": high, "n": n},
                "caveat": (
                    f"Only {n} human-labeled pairs: the kappa interval is wide, so treat agreement as indicative."
                    if n < min_human_pairs
                    else None
                ),
            }
    return result
