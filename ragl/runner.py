"""Experiment runs: one config, one corpus version, one chunk set, one retriever.

Everything that can change a result goes into ``config_hash``. The
``result_hash`` covers the canonical, sorted per-question outcomes (ranked
chunk ids, hit ranks, attribution) and never latency, so identical inputs
always give an identical result hash.
"""

from __future__ import annotations

import platform
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

import numpy as np
import yaml

import ragl
from ragl.embed import Embedder, build_embedder
from ragl.generation import AnswersFile, Generator, OllamaGenerator, attribute, is_correct
from ragl.gold import load_gold, resolve_all
from ragl.hashing import hash_obj
from ragl.metrics import DEFAULT_RELEVANCE_THRESHOLD, METRICS, best_coverage, score_ranking
from ragl.retrievers import BM25Retriever, DenseRetriever, HybridRetriever, Retriever
from ragl.stats import DEFAULT_RESAMPLES, bootstrap_mean
from ragl.store import ChunkSet, Store

DEFAULTS: dict[str, Any] = {
    "k": 5,
    "relevance_threshold": DEFAULT_RELEVANCE_THRESHOLD,
    "fuzzy_threshold": 0.85,
    "seed": 0,
    "bootstrap_resamples": DEFAULT_RESAMPLES,
    "generator": None,
}


@dataclass
class RunConfig:
    raw: dict
    base_dir: Path

    @property
    def name(self) -> str:
        return self.raw["name"]

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def path(self, key: str) -> Path:
        p = Path(self.raw[key])
        return p if p.is_absolute() else self.base_dir / p


def load_config(source: str | Path | dict, base_dir: str | Path | None = None, **overrides: Any) -> RunConfig:
    """Read a run YAML (or dict), fill defaults and validate the required keys.

    Relative paths in the config resolve against the config file's folder.
    """
    if isinstance(source, dict):
        raw, base = dict(source), Path(base_dir or ".")
    else:
        path = Path(source)
        raw, base = yaml.safe_load(path.read_text(encoding="utf-8")) or {}, Path(base_dir or path.parent)
    raw = {**DEFAULTS, **raw, **{k: v for k, v in overrides.items() if v is not None}}
    missing = [key for key in ("name", "corpus", "retriever", "gold") if key not in raw]
    if missing:
        raise ValueError(f"run config is missing {missing}")
    if isinstance(raw["retriever"], str):
        raw["retriever"] = {"type": raw["retriever"]}
    if _needs_chunks(raw["retriever"]) and "chunker" not in raw:
        raise ValueError("run config needs a `chunker` ({name, params}) for built-in retrievers")
    return RunConfig(raw, base)


def _needs_chunks(spec: dict) -> bool:
    return spec["type"] != "http"


def _embedder_spec(spec: dict) -> str | dict | None:
    """The single embedder a retriever tree needs, if any."""
    if spec["type"] == "dense":
        return spec.get("embedder", "hashing:256")
    if spec["type"] == "hybrid":
        found = [e for m in spec["members"] if (e := _embedder_spec(m if isinstance(m, dict) else {"type": m}))]
        return found[0] if found else None
    return None


def build_retriever(spec: dict, store: Store | None, chunk_set: ChunkSet | None, embedder: Embedder | None) -> Retriever:
    kind = spec["type"]
    if kind == "bm25":
        return BM25Retriever(store.chunks(chunk_set.id), k1=spec.get("k1", 1.5), b=spec.get("b", 0.75))
    if kind == "dense":
        return DenseRetriever(store, chunk_set.id, embedder)
    if kind == "hybrid":
        members = [build_retriever(m if isinstance(m, dict) else {"type": m}, store, chunk_set, embedder) for m in spec["members"]]
        return HybridRetriever(members, rrf_k=spec.get("rrf_k", 60), depth=spec.get("depth", 50))
    if kind == "http":
        from ragl.adapters.qa_service import QAServiceRetriever

        return QAServiceRetriever.from_spec(spec)
    raise ValueError(f"unknown retriever type {kind!r}")


def build_generator(config: RunConfig, retriever: Retriever) -> Generator | None:
    spec = config["generator"]
    if not spec:
        return None
    if isinstance(spec, str):
        spec = {"type": spec}
    if spec["type"] == "file":
        return AnswersFile(config.base_dir / spec["path"] if not Path(spec["path"]).is_absolute() else spec["path"])
    if spec["type"] == "ollama":
        return OllamaGenerator(**{key: value for key, value in spec.items() if key != "type"})
    if spec["type"] == "retriever":
        if not hasattr(retriever, "answer"):
            raise ValueError("generator `retriever` needs a retriever that also answers (the http adapter)")
        return retriever  # type: ignore[return-value]
    raise ValueError(f"unknown generator type {spec['type']!r}")


def _git_commit(cwd: Path) -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def environment(store: Store, embedder: Embedder | None, cwd: Path) -> dict:
    def version(pkg: str) -> str | None:
        try:
            return importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            return None

    return {
        "ragl": ragl.__version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "rank_bm25": version("rank_bm25"),
        "store": type(store).__name__,
        "embedder": embedder.name if embedder else None,
        "git_commit": _git_commit(cwd),
    }


@dataclass
class RunOutcome:
    run_id: int
    run: dict
    results: list[dict] = field(default_factory=list)


def _percentile(values: list[float], q: float) -> float | None:
    return float(np.percentile(values, q)) if values else None


def summarize(results: list[dict], resamples: int, seed: int) -> dict:
    """Run-level metrics with bootstrap intervals, overall and per split."""
    scored = [r for r in results if r["status"] != "unresolvable"]

    def block(rows: list[dict]) -> dict:
        out: dict[str, Any] = {"n": len(rows)}
        for m in METRICS:
            out[m] = bootstrap_mean([r["scores"][m] for r in rows], resamples, seed).as_dict()
        return out

    splits = sorted({r["split"] for r in scored})
    attribution: dict[str, int] = {}
    for r in scored:
        label = r["detail"]["attribution"]
        attribution[label] = attribution.get(label, 0) + 1
    latencies = [r["latency_ms"] for r in results]
    return {
        "overall": block(scored),
        "splits": {s: block([r for r in scored if r["split"] == s]) for s in splits},
        "counts": {
            "questions": len(results),
            "scored": len(scored),
            "unresolvable": sum(r["status"] == "unresolvable" for r in results),
            "partial": sum(r["status"] == "partial" for r in results),
            "span_split_across_chunks": sum(
                1 for r in scored if r["detail"].get("best_coverage") is not None and not r["detail"]["span_retrievable"]
            ),
        },
        "attribution": dict(sorted(attribution.items())),
        "citations": _citation_summary(scored),
        "latency_ms": {"p50": _percentile(latencies, 50), "p95": _percentile(latencies, 95)},
    }


def _citation_summary(rows: list[dict]) -> dict | None:
    checks = [r["detail"]["citation_check"] for r in rows if "citation_check" in r["detail"]]
    if not checks:
        return None
    return {
        "checked": len(checks),
        "all_among_retrieved": sum(c["among_retrieved"] for c in checks),
        "supports_gold": sum(c["supports_gold"] for c in checks),
    }


def result_hash(results: list[dict]) -> str:
    return hash_obj(
        sorted(
            [r["question_id"], r["status"], r["ranked_chunk_ids"], r["gold_hit_rank"], r["detail"]["attribution"]]
            for r in results
        )
    )


def execute(store: Store, config: RunConfig) -> RunOutcome:
    version = store.get_version(str(config["corpus"]))
    docs = {d.doc_id: d.text for d in store.documents(version.id)}
    gold = load_gold(config.path("gold"))
    resolutions = resolve_all(gold, docs, config["fuzzy_threshold"])
    k, threshold = int(config["k"]), float(config["relevance_threshold"])

    emb_spec = _embedder_spec(config["retriever"])
    embedder = build_embedder(emb_spec) if emb_spec else None
    chunk_set: ChunkSet | None = None
    chunks_by_doc: dict[str, list] = {}
    if _needs_chunks(config["retriever"]):
        chunker = config["chunker"]
        name = chunker["name"] if "@" in chunker["name"] else f"{chunker['name']}@1"
        chunk_set = store.find_chunk_set(version.id, name, chunker.get("params", {}), embedder.name if embedder else None)
        for c in store.chunks(chunk_set.id):
            chunks_by_doc.setdefault(c.doc_id, []).append(c)
    retriever = build_retriever(config["retriever"], store, chunk_set, embedder)
    if hasattr(retriever, "bind_corpus"):
        retriever.bind_corpus(docs)  # type: ignore[attr-defined]
    generator = build_generator(config, retriever)
    if isinstance(generator, OllamaGenerator):
        generator.bind_corpus(docs)

    results: list[dict] = []
    for q in gold.questions:
        res = resolutions[q.question_id]
        started = time.perf_counter()
        refs = retriever.retrieve(q.question, k)
        latency = (time.perf_counter() - started) * 1000
        detail: dict[str, Any] = {
            "resolution": res.status,
            "problems": res.problems,
            "gold_spans": [[s.doc_id, s.start, s.end, s.grade, s.method] for s in res.spans],
            "ranked": [[r.doc_id, r.start, r.end] for r in refs],
        }
        if res.status == "unresolvable":
            score = None
            detail.update(best_coverage=None, span_retrievable=None, attribution="unresolvable")
        else:
            score = score_ranking(refs, res.spans, k, threshold)
            if chunk_set is not None:
                cov = best_coverage([c for s in res.spans for c in chunks_by_doc.get(s.doc_id, [])], res.spans)
                detail.update(best_coverage=round(cov, 4), span_retrievable=cov >= threshold)
            else:
                detail.update(best_coverage=None, span_retrievable=None)
            answer = generator.answer(q, refs) if generator else None
            correct = is_correct(answer, q.answers)
            detail.update(answer=answer, correct=correct, attribution=attribute(score.hit_rank is not None, correct))
            if answer is not None and hasattr(retriever, "last_citations"):
                from ragl.adapters.qa_service import check_citations

                citations = list(retriever.last_citations)  # type: ignore[attr-defined]
                detail["citations"] = citations
                detail["citation_check"] = check_citations(citations, refs, res.spans, threshold).as_dict()
        results.append(
            {
                "question_id": q.question_id,
                "split": q.split,
                "status": res.status,
                "ranked_chunk_ids": [r.chunk_id for r in refs],
                "gold_hit_rank": score.hit_rank if score else None,
                "scores": score.as_dict() if score else {m: None for m in METRICS},
                "detail": detail,
                "latency_ms": round(latency, 3),
            }
        )

    hashed_config = dict(config.raw)
    hashed_config.pop("name", None)
    hashed_config.pop("description", None)
    hashed_config["gold"] = gold.content_hash
    if isinstance(generator, (AnswersFile, OllamaGenerator)):
        hashed_config["generator"] = generator.name
    config_hash = hash_obj(
        {
            "config": hashed_config,
            "corpus_manifest": version.manifest_hash,
            "chunk_set": chunk_set.content_hash if chunk_set else None,
            "embedder": embedder.name if embedder else None,
            "retriever": retriever.name,
            "ragl": ragl.__version__,
        }
    )
    run = {
        "name": config.name,
        "config_hash": config_hash,
        "config": config.raw,
        "corpus_version": version.label,
        "chunk_set": chunk_set.id if chunk_set else 0,
        "retriever": retriever.name,
        "k": k,
        "metrics": summarize(results, int(config["bootstrap_resamples"]), int(config["seed"])),
        "result_hash": result_hash(results),
        "environment": {**environment(store, embedder, config.base_dir), "gold_hash": gold.content_hash},
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    run_id = store.save_run(run, results)
    return RunOutcome(run_id, {**run, "id": run_id}, results)
