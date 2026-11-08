# Design decisions

**Labels are spans, not chunk ids.** A question points at a document and a
quote. The quote is re-located in every corpus version (exact, then
normalized, then fuzzy), and relevance is judged by character overlap. Labels
survive re-chunking, and an external service with its own chunking is scored
the same way as the built-in retrievers.

**Fuzzy matches cannot silently change the truth.** A fuzzy match that
changes a number, or loses every accepted answer, is reported as "ground
truth changed" and the question is left out of the scores. Otherwise an
update from "5 days" to "8 days" would quietly resolve to the new sentence
and grade answers against the wrong fact.

**Unresolvable questions are listed, never scored.** Counting them as misses
would blame the retriever for a labeling problem; dropping them would hide
it. Every run and diff lists them along with the reason.

**Each gold span earns its nDCG gain once.** With overlapping chunks,
several chunks can cover the same passage; crediting each of them would push
nDCG above 1.

**Publishing is one transaction.** Ingest stages documents invisibly.
`index` computes embeddings before opening the transaction, then writes
them, the chunk set and both `published` flags together. A crash at any
point leaves the previous state intact.

**An embedder swap makes a new chunk set.** Vectors from two models never
share a set, and a dense retriever refuses a chunk set indexed by a different
embedder. The embedder's name includes the Ollama weights digest, so pulling
an updated model with the same tag counts as a different embedder.

**Exact vector search.** pgvector is queried with an exact cosine scan, not
an ANN index, and ties break on chunk id. An approximate index would make
results depend on index build order and break `result_hash` reproducibility.
Corpora for this kind of evaluation are small enough that a full scan is
fine.

**`result_hash` excludes latency and scores.** It covers question ids,
statuses, ranked chunk ids, hit ranks and attribution labels: everything
that should be identical when the inputs are identical.

**Two backends, one schema.** SQLite needs no setup and runs the whole test
suite. PostgreSQL with pgvector is the target, and CI runs the same store
tests against it.

**Percentile bootstrap, paired by question.** Two runs over the same
questions are compared by resampling question indices and taking the mean
difference. An interval that includes zero is reported as inconclusive. For
judge flip rates, a proportion, a Wilson interval is used instead.

**Hand-written statistics.** Metrics, bootstrap, kappa and attribution are
small enough to write and test against hand-computed fixtures. Libraries are
used only for BM25 (`rank_bm25`), embeddings (Ollama) and vectors (pgvector).

**The hashing embedder is a test double.** It makes the dense and hybrid
code paths runnable offline and in CI. It is lexical, not semantic, and its
results must not be reported as dense retrieval.

**Not reimplemented: RAGAS, ARES.** RAGAS scores faithfulness and relevance
with LLM prompts; ARES trains lightweight judges and calibrates them with a
small human-labeled set (prediction-powered inference). This lab is narrower:
it attributes retrieval regressions with span-level ground truth and treats
the LLM judge as something to audit (order flips, agreement with humans)
before trusting it.
