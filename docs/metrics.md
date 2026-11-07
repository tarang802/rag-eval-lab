# Metrics

Every number rag-eval-lab reports comes from the definitions on this page.
`tests/test_metrics.py` checks each one against values worked out by hand.

## Relevance

A question is labeled with one or more **gold spans**: a document, a quoted
passage and a grade (a positive integer, default 1). Before scoring, each
quote is located in that corpus version's text (see "Gold span resolution"
below), which gives a character range `[span_start, span_end)`.

A retrieved chunk covering `[chunk_start, chunk_end)` of the same document has

```
coverage = |[chunk_start, chunk_end) ∩ [span_start, span_end)| / (span_end - span_start)
```

and the chunk is **relevant** to that span when `coverage >= threshold`. The
default threshold is **0.5**: a chunk must contain at least half of the gold
passage. It is set per run with `relevance_threshold` and is part of the
config hash.

Relevance uses character offsets, never chunk ids. That means a service with
its own chunking is scored the same way as the built-in retrievers, and
labels survive when chunk ids change.

A consequence worth knowing: if a gold span is longer than twice the chunk
size, or a chunker cuts it in the middle, **no** single chunk reaches the
threshold, and no retriever can score on that question. The lab records the
best coverage any chunk in the chunk set achieves (`best_coverage`) so a
report can say "the span is split across chunks" rather than blaming the
retriever.

## Per-question scores

The retriever returns its top `k` chunks, ranked from 1 to `k`.

- **Hit rank**: the rank of the first relevant chunk in the top `k`, or none.
- **Recall@K**: 1 if the hit rank exists, else 0. Averaged over questions,
  this is the share of questions with a relevant chunk in the top `k` (often
  called hit rate).
- **Reciprocal rank**: `1 / hit_rank`, or 0 when nothing relevant is in the
  top `k`. The mean over questions is **MRR**. Since only `k` results are
  retrieved, this is MRR@K.
- **nDCG@K**: graded relevance with a `log2(rank + 1)` discount.

  ```
  DCG@K  = sum over ranks r = 1..K of gain_r / log2(r + 1)
  IDCG@K = the same sum over the gold grades sorted from highest to lowest, cut at K
  nDCG@K = DCG@K / IDCG@K
  ```

  `gain_r` is the grade of the highest-grade gold span that the chunk at rank
  `r` covers and that no earlier chunk has already been credited for. Each
  gold span earns its grade **once**. Without that rule, overlapping chunks
  that all cover the same passage would push nDCG above 1. Gains are linear
  in the grade (not `2^grade - 1`).

## Aggregation

Run-level metrics are means over the **resolved** questions: `resolved` and
`partial` resolutions (see below). Questions whose spans cannot be located
are counted and listed as `unresolvable` and are left out of the means, so
they are never scored as misses or hits. Metrics are reported overall and
for each split (`main`, `paraphrased`, `holdout`).

## Intervals

- **One run**: a percentile bootstrap of the mean over questions, 95% by
  default.
- **Two runs** (`ragl diff`, `ragl gate`): a paired bootstrap over the
  questions both runs resolved. Each of `B` resamples (default 10,000) draws
  question indices with replacement and takes the mean of
  `metric_b - metric_a`. The 95% interval is the 2.5th to 97.5th percentile
  of those means. The change is labeled:
  - `improved` when the whole interval is above 0,
  - `regressed` when the whole interval is below 0,
  - `inconclusive` when the interval includes 0.

  For latency, lower is better, so the labels are flipped.

The resampling seed is the run's `seed`, so intervals are reproducible.

## Gold span resolution

For each corpus version, every quote is located in its document by trying
these in order:

1. **exact**: a substring match. If the quote appears more than once, the
   occurrence nearest the label's `span_start` hint wins, otherwise the
   first.
2. **normalized**: the same search after Unicode NFKC, casefolding,
   collapsing whitespace, mapping curly quotes and dashes to ASCII, and
   dropping markdown table and emphasis markers (`| * _` and backtick). The
   match is mapped back to original character offsets.
3. **fuzzy**: the best window by `difflib` similarity, accepted at
   similarity `>= 0.85`. Two guards apply. If the numbers in the match
   differ from those in the quote, or the question lists accepted answers
   and none appears in the match, the question is flagged as **ground truth
   changed** instead of resolved.

A question resolves when all of its spans resolve, is `partial` when some
do, and is `unresolvable` when none do. Unresolvable and partial questions
are listed in every report, along with each problem found.

## Failure attribution

When a run has answers (from a generator or an answers file) and the
question lists accepted answers, an answer is **correct** if, after
normalization, it contains one of them. Each question then gets one label:

| gold span in top K | answer correct | label |
|---|---|---|
| yes | yes | `ok` |
| yes | no | `generation` (the right passage was there; the answer was still wrong) |
| no | no | `retrieval` (the right passage never reached the generator) |
| no | yes | `lucky_or_leaked` (right without the evidence: prior knowledge, a leaked question, or an unlabeled passage) |

Without answers, a question is only `hit` or `miss`.
