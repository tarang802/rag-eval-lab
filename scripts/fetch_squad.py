"""Download SQuAD v1.1 dev and write a subset as a corpus directory plus gold file.

Usage: python scripts/fetch_squad.py [--articles 20] [--questions 300] [--seed 0] [--out data/squad]

Source: Rajpurkar et al., "SQuAD: 100,000+ Questions for Machine
Comprehension of Text" (EMNLP 2016), dev-v1.1.json, CC BY-SA 4.0.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import httpx

from ragl.datasets import SQUAD_DEV_URL, load_squad, squad_subset, write_subset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--articles", type=int, default=20)
    parser.add_argument("--questions", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("data/squad"))
    args = parser.parse_args()

    raw = args.out / "dev-v1.1.json"
    if not raw.exists():
        args.out.mkdir(parents=True, exist_ok=True)
        print(f"downloading {SQUAD_DEV_URL}")
        resp = httpx.get(SQUAD_DEV_URL, follow_redirects=True, timeout=120)
        resp.raise_for_status()
        raw.write_bytes(resp.content)
    docs, gold = squad_subset(load_squad(raw), args.articles, args.questions, args.seed)
    write_subset(docs, gold, args.out)
    chars = sum(len(t) for t in docs.values())
    print(f"wrote {len(docs)} documents ({chars:,} characters) and {len(gold)} questions to {args.out}")


if __name__ == "__main__":
    main()
