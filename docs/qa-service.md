# Testing the Local-First Document QA service

The QA service (FastAPI + Ollama + ChromaDB) is one system under test. The
lab talks to it over HTTP through `ragl/adapters/qa_service.py`.

## What the adapter needs from the service

The service already has `POST /ask`, which streams the answer and returns the
cited sources as a URL-encoded JSON list in the `X-Sources` header. The
adapter uses that for answers and the citation check.

Ranking metrics also need the ranked chunks themselves, which `/ask` does
not return. Add this endpoint next to `/ask` in the service's `main.py`. It
reuses the service's own `get_context` and `describe_source`:

```python
class RetrieveRequest(BaseModel):
    query: str
    k: int = 5


@app.post("/retrieve")
def retrieve(request: RetrieveRequest):
    """Ranked chunks for a query, for offline evaluation."""
    documents, metadatas = get_context(request.query, k=request.k)
    return {
        "chunks": [
            {"id": str(i), "source": describe_source(meta), "text": doc}
            for i, (doc, meta) in enumerate(zip(documents, metadatas))
        ]
    }
```

## How chunks are scored

The service chunks PDFs its own way, so its chunk ids mean nothing to the
lab. For each returned chunk the adapter:

1. maps the source label (`leave-policy.pdf p.3`) to a corpus document. It
   matches the file stem by default (`leave-policy.pdf` → `leave-policy.md`);
   add a `source_map` for anything else,
2. locates the chunk text in that document, using the same
   exact → normalized → fuzzy search as the gold labels, which gives a
   character span,
3. scores the span like any built-in retriever (see `docs/metrics.md`).

A chunk whose text cannot be placed (for example, PDF extraction differs too
much from the corpus text) keeps its rank but can never count as relevant.
If many chunks come back unplaceable, evaluate against a corpus made from
the same extracted text the service indexed.

## Run config

```yaml
name: qa-service-v1
corpus: v1                      # the version whose documents were uploaded to the service
retriever:
  type: http
  url: http://127.0.0.1:8000
  source_map: {"Leave Policy 2026.pdf": leave-policy.md}   # optional
generator: retriever            # answers come from POST /ask
gold: ../gold.yaml
k: 5
```

The corpus version must be published, so index it once (a keyword-only
chunk set is enough: `ragl index --chunk-set N`).

## Citation check

For each answered question the run records:

- `among_retrieved`: every cited source maps to a chunk that was retrieved
  for that question. A citation of an unretrieved source shows up as
  `unretrieved:<source>`.
- `supports_gold`: at least one cited chunk covers the gold span (same
  relevance threshold as the metrics).

The run summary counts both under `metrics.citations`.
