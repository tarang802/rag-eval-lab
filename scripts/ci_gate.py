"""Evaluate a baseline and a candidate run config on a fresh store, then gate.

Usage: python scripts/ci_gate.py BASELINE.yaml CANDIDATE.yaml [--report out.md]

Each config may name ``corpus_dir`` (relative to the config file); the
script ingests it under the config's ``corpus`` label and builds whatever
chunk set and embeddings the config needs. Exit code 1 means a metric
regressed beyond its interval, or the lexical-overlap check warned.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from ragl import pipeline
from ragl.diff import compare
from ragl.report import render_diff
from ragl.runner import _embedder_spec, execute, load_config
from ragl.store import SQLiteStore, StoreError


def prepare(store: SQLiteStore, config_path: Path, name: str) -> int:
    config = load_config(config_path, name=name)
    raw = config.raw
    if "corpus_dir" in raw:
        pipeline.ingest(store, config.path("corpus_dir"), str(raw["corpus"]))
    if "chunker" in raw:
        chunker = raw["chunker"]
        cs = pipeline.chunk(store, str(raw["corpus"]), chunker["name"], chunker.get("params", {}))
        pipeline.index(store, cs.id, _embedder_spec(raw["retriever"]))
    return execute(store, config).run_id


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        store = SQLiteStore(Path(tmp) / "ci.db")
        try:
            a = prepare(store, args.baseline, "baseline")
            b = prepare(store, args.candidate, "candidate")
            d = compare(store, a, b)
        except StoreError as e:
            print(f"cannot evaluate: {e}", file=sys.stderr)
            return 2
        finally:
            store.close()
        text = render_diff(d)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text, encoding="utf-8")
    print(text)
    if d.regressions:
        for x in d.regressions:
            print(f"GATE FAILED: {x.metric} regressed {x.delta:+.3f} [{x.low:+.3f}, {x.high:+.3f}]", file=sys.stderr)
        return 1
    print("gate passed: no metric regressed beyond its interval")
    return 0


if __name__ == "__main__":
    sys.exit(main())
