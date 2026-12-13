# Architecture

The research notebooks build a RAG system one piece at a time. This is the code they
feed, and the map between the two.

```
data/*.pdf --> data_loader --> chunk_documents --> FAISS index --+
                                                                  +--> Retriever --> graph --> answer + sources
                     GeminiEmbeddings (cached) -------------------+
```

## Modules

| Module | What it owns |
| --- | --- |
| `rag/config.py` | Every knob in one place: models, chunk size, top-k, rate limits. Environment overrides in `.env.example`. |
| `rag/data_loader.py` | Reads a safety data sheet and returns one `Document` per numbered section (1-16), with product, section title, issue date and source file as metadata. |
| `rag/models.py` | Gemini chat models and embeddings behind the interfaces the notebooks use, plus a disk cache and a request pacer. |
| `rag/guardrails.py` | Input and output screening: the Llama Guard 3 task, thirteen categories and `safe` / `unsafe S<code>` output contract, run on Gemini. |
| `rag/vectorstore.py` | Chunking with contextual headers, FAISS, BM25, weighted reciprocal-rank fusion, and the LLM re-ranker. |
| `rag/pipeline.py` | Three LangGraph graphs: basic, guarded, reranked. Each node records its own latency. |
| `rag/evaluation.py` | Retrieval metrics (recall@k, MRR) and Ragas scoring, with a judge cache so a re-run costs nothing. |
| `rag/runtime.py` | Loads corpus, chunks, embeddings and the saved index in one call. |
| `rag/cli.py` | `build-index`, `info`, `ask`. |
| `app.py` | Web UI over the same graph. |
| `scripts/` | Corpus fetch, evaluation stages, figures, latency measurement, test-set verification. |

## The three graphs

```
basic:     START -> retrieve -> generate -> END
guarded:   START -> guard_input -+-(blocked)-> END
                                 +-(ok)-> retrieve -> generate -> guard_output -> END
reranked:  START -> retrieve 5 -> re-rank to 3 -> generate -> END
```

`guarded` is what `app.py` runs. `basic` is what the retriever and prompt comparisons
run, so a retrieval change is not hidden behind a guard decision.

## Two substitutions, both forced, both visible in the code

**Ollama to Gemini.** The notebooks call a local Ollama server with `llama3.2`,
`nomic-embed-text` and `llama-guard3`. This build has no GPU and no Ollama, so
generation and embeddings go to the Gemini API, on the free tier. The pipeline shape,
the prompts, the retrieval strategies and the evaluation are unchanged.

**Llama Guard 3 to a re-implementation.** `rag/guardrails.py` uses the same task
description, the same thirteen hazard categories (S1-S13) and the same output contract
as Llama Guard 3, but the classifier is Gemini. It is a re-implementation of the
protocol, not the Llama Guard model, and the 10/10 on the battery in `docs/results.md`
belongs to this implementation.

**Chainlit to a standard-library UI.** `requirements.txt` originally pinned Chainlit
for `app.py`. That stack does not import in a clean install: `chainlit` pulls
`literalai`, which imports `traceloop.sdk`, which imports
`opentelemetry.sdk._logs.export.LogExporter`, which current `opentelemetry-sdk`
releases no longer export. Rather than ship a file that cannot start, `app.py` is a
small `http.server` app with no dependencies beyond the pipeline itself.

## Why the chunk header exists

A safety data sheet's section body never repeats which product it belongs to, and
these ten sheets are near-identical in wording. Without a header both retrievers
ranked the wrong grade's section first. Every chunk is therefore indexed as:

```
[STYRON(TM) 486M Natural Polystyrene | Section 9: Physical and Chemical Properties]
9. PHYSICAL AND CHEMICAL PROPERTIES ...
```

`docs/results.md` records what that changed, measured.
