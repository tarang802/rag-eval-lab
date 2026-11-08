# rag-eval-lab

After you change your documents, your chunker or your retrieval settings: did
retrieval get better or worse, and why?

rag-eval-lab versions a document corpus, runs a labeled question set against
retrievers, reports ranking metrics with confidence intervals, lists exactly
which questions regressed and why, and audits whether an LLM judge can be
trusted.

```
corpus dir ──► corpus version (content-hashed) ──► chunk set ──► index (BM25 / pgvector)
                                                                       │
gold questions (document + quoted span) ──► re-located per version ────┤
                                                                       ▼
                                          run: metrics + bootstrap intervals
                                                                       │
                                  ragl diff ──► regressed questions, attribution, CI gate
judge audit: answer pairs ──► judged in both orders ──► flip rate, kappa vs humans
```

## Why it exists

- **Labels tied to chunk ids break when chunks change.** Here a question
  points at a document and a quote. The quote is re-located in every corpus
  version; if it can't be found, or the facts in it changed, the question is
  flagged instead of quietly dropped.
- **Small question sets are noisy.** Every difference between two runs comes
  with a paired-bootstrap 95% interval. If the interval includes zero, the
  change is reported as *inconclusive*.
- **"The bot got worse" doesn't tell you where.** Each question is
  attributed to retrieval (the evidence never reached the generator),
  generation (it did, but the answer was still wrong), or lucky/leaked.
- **LLM judges have position bias.** Every pair is judged in both orders,
  and the flip rate and agreement with human labels are published.

## Quick start

```bash
pip install -e ".[dev]"
```

```bash
ragl ingest examples/handbook/v1 --label v1
```

```bash
ragl chunk --corpus v1 --chunker fixed --param size=400 --param overlap=50
```

```bash
ragl index --chunk-set 1
```

```bash
ragl build examples/handbook/v2 --label v2 --chunker fixed --param size=400 --param overlap=50
```

```bash
ragl eval --config examples/handbook/runs/bm25-v1.yaml
```

```bash
ragl eval --config examples/handbook/runs/bm25-v2.yaml
```

```bash
ragl diff bm25-v1 bm25-v2
```

By default the store is SQLite at `.ragl/ragl.db`. Set
`RAGL_DATABASE_URL=postgresql://...` to use PostgreSQL with pgvector
(`docker compose up -d` starts PostgreSQL and Ollama).

## What the example shows

The example corpus is a fictional seven-document company handbook with 63
hand-written questions (38 main, 17 paraphrased, 8 holdout). Version 2
inserts a paragraph before the leave-entitlement table, changes the
carry-over allowance from 5 to 8 days, deletes the volunteering-day sentence
and rewords the receipt rule.

BM25, k = 3, fixed 400-character chunks with 50 overlap (paired bootstrap, 10,000 resamples):

| metric | v1 | v2 | v2 − v1 | 95% CI | verdict |
|---|---|---|---|---|---|
| Recall@3 | 0.803 | 0.820 | +0.016 | [−0.033, +0.066] | inconclusive |
| MRR | 0.751 | 0.765 | +0.014 | [−0.011, +0.044] | inconclusive |
| nDCG@3 | 0.765 | 0.779 | +0.014 | [−0.016, +0.049] | inconclusive |

What the diff reports beyond those numbers:

- `leave-carry-over`: **ground truth changed** (the numbers in the quote
  differ). The question is left out of the scores instead of being graded
  against the new fact.
- `leave-volunteering`: **quote not found** (deleted in v2).
- `exp-receipt`: resolved **fuzzily** to the reworded sentence.
- The leave table is now split across two chunks (best single-chunk
  coverage drops from 1.00 to 0.73).
- A visible +1.6-point recall change that is **not significant**: with 61
  paired questions the interval spans zero.

The split also exposes lexical leakage. Main-split questions copy the
handbook's wording, and BM25 reaches recall 1.00 on them. On the
paraphrased split it reaches only 0.41–0.47. `ragl report --lexical
BM25_RUN:DENSE_RUN` flags a gap like that once a real dense run is
available.

These numbers come from BM25 only. The dense and hybrid configs that use
Ollama (`runs/dense-v1.yaml`, `runs/hybrid-ollama-v1.yaml`) need `ollama
pull nomic-embed-text` first. `hashing-v1` and `hybrid-v1` use the offline
hashing embedder, a lexical test double, so do not read them as dense
results.

## Commands

| command | does |
|---|---|
| `ragl ingest DIR --label L` | stage a corpus version (invisible until indexed) |
| `ragl chunk --corpus L --chunker fixed\|structure --param k=v` | stage a chunk set |
| `ragl index --chunk-set N --embedder none\|hashing:256\|ollama:MODEL\|'{type: ollama, ...}'` | embed and publish in one transaction |
| `ragl build DIR --label L ...` | all three |
| `ragl eval --config run.yaml` | run the questions, store the run |
| `ragl resolve --corpus L --gold gold.yaml` | show quotes that don't resolve exactly |
| `ragl diff A B` | metric changes with intervals, regressed questions, attribution |
| `ragl report --run ... --diff A:B --lexical BM25:DENSE --out report.md` | markdown report |
| `ragl gate --baseline A --candidate B` | exit 1 if a metric regresses beyond its interval |
| `ragl judge-audit --pairs pairs.jsonl --human-labels labels.jsonl` | flip rate, position bias, kappa |
| `ragl serve` | `/healthz` and Prometheus `/metrics` |

## Run config

```yaml
name: bm25-v1
corpus: v1
chunker: {name: fixed, params: {size: 400, overlap: 50}}
retriever: {type: bm25}           # dense | hybrid | http
gold: ../gold.yaml
k: 3
seed: 13                          # bootstrap seed
relevance_threshold: 0.5          # share of the gold span a chunk must cover
bootstrap_resamples: 10000
generator: {type: file, path: answers.jsonl}   # optional, enables attribution
```

Everything that can change a result goes into `config_hash`: the config,
the gold file's content, the corpus manifest, the chunk set's content, the
pinned embedder and the code version. `result_hash` covers the sorted
per-question outcomes, so identical inputs give an identical hash.

## Systems under test

`retriever: {type: http, url: ...}` evaluates the Local-First Document QA
service. Its chunks are mapped back to corpus spans, its answers are
attributed, and its citations are checked mechanically: each cited chunk
must have been retrieved and must contain the supporting span. See
[docs/qa-service.md](docs/qa-service.md) for the small `/retrieve` endpoint
the service needs.

## Guarantees and their tests

| guarantee | test |
|---|---|
| identical inputs give an identical `result_hash` | `tests/test_runner.py::test_identical_inputs_give_identical_result_hash` |
| publishing a corpus version is atomic | `tests/test_store.py::test_failure_inside_publish_transaction_rolls_back`, `test_interrupted_index_build_leaves_nothing_visible` |
| metrics match hand-computed fixtures | `tests/test_metrics.py` |
| every difference carries an interval and the right label | `tests/test_diff.py::test_every_difference_carries_an_interval_and_label` |
| gold spans resolve consistently across versions or are flagged | `tests/test_gold.py`, `tests/test_diff.py::test_diff_finds_split_table_and_flags_changed_ground_truth` |
| no judge call is repeated for cached inputs | `tests/test_judge.py::test_interrupted_audit_resumes_without_repeating_calls` |

Failure cases covered: shifted chunk boundaries, an embedding-model swap,
duplicate documents, an empty corpus, an interrupted index build, a deleted
gold quote, a judge failure mid-run followed by a resume, and a corpus
update that changes ground truth.

Definitions: [docs/metrics.md](docs/metrics.md). Design choices:
[docs/decisions.md](docs/decisions.md).

## Datasets

- `examples/handbook`: written for this project. 7 documents in two
  versions, 63 questions.

## License

MIT
