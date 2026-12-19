# Operational GenAI: From Pilot to Production

A retrieval-augmented generation pipeline over manufacturer safety data sheets, with
the retrieval, prompt, guardrail and evaluation choices measured rather than asserted.

It answers questions about ten STYRON polystyrene safety data sheets (SDS), and every
answer lists the section it came from.

```
Q: What is the relative density of STYRON 486M?

The relative density (water = 1) of STYRON(TM) 486M Natural Polystyrene is
1.04 - 1.06 (Literature).

Sources: STYRON(TM) 486M Natural Polystyrene | Section 9: Physical and Chemical Properties
```

## Demo

Also on YouTube: [rag-in-production - grounded answers with sources](https://youtu.be/AJEN4oLSUgo).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env          # then put a Gemini API key in it (free tier is enough)

python scripts/fetch_corpus.py     # download the corpus + manifest
python -m rag.cli build-index      # parse 160 sections, embed, index 282 chunks
python -m rag.cli ask "What PPE is required when handling STYRON 486M?"

python app.py                      # web UI on http://127.0.0.1:8000
```

`python -m rag.cli ask` also takes `--retriever vector|bm25|hybrid`, `--guard`,
`--rerank` and `--json`.

## Demo

`docs/demo/rag-demo.mp4` is a 14-second capture of three questions answered by the
running pipeline, with the sources and the per-stage timings from that run. The same
output as text: `docs/demo/rag-demo-transcript.txt`. Regenerate it with
`python scripts/make_demo_video.py` (it asks the questions for real and renders what
came back).

## What is measured

| Question | Answer | Where |
| --- | --- | --- |
| Does retrieval find the right product and section? | Vector and hybrid: recall@3 1.00, MRR 0.96. BM25: recall@3 0.77 | `docs/results.md` 1 |
| Does a product header in the chunk matter? | Without it, the gold section sat at rank 60 of 282 and answers scored 0.00 faithfulness; with it, rank 1 and 1.00 | `docs/results.md` 2 |
| Which chunk size? | BM25 recall@1 rises 0.46 to 0.62 from 500 to 2000 characters | `docs/results.md` 3 |
| Are answers grounded? | Ragas faithfulness 1.00, context recall 1.00 (vector and hybrid) | `docs/results.md` 4 |
| Do the four prompt strategies differ? | Not on faithfulness with correct retrieval; they differ on refusal behaviour | `docs/results.md` 5 |
| Is LLM re-ranking worth it? | One ordering fix for five extra model calls per question | `docs/results.md` 6 |
| Does the guard work? | 10/10 on the battery, 565 ms mean | `docs/results.md` 7 |
| What does a question cost? | 3.5 s basic, 11.9 s guarded, cache off | `docs/results.md` 9 |

Every number is produced by `scripts/run_eval.py` from `artifacts/results/` and drawn
by `scripts/make_figures.py`. Nothing is typed into the docs by hand.

## Layout

| Path | What it is |
| --- | --- |
| `rag/` | The pipeline: loader, models, guardrails, vectorstore, graphs, evaluation, CLI |
| `app.py` | Web UI over the same graph (standard library, no extra dependencies) |
| `scripts/` | Corpus fetch, evaluation stages, figures, latency, test-set verification |
| `eval/testset.json` | 13 questions with reference answers checked against the corpus |
| `research/` | The six notebooks the pipeline was built from |
| `docs/` | `architecture.md`, `corpus.md`, `results.md`, `notebooks-vs-code.md`, `figures/`, `demo/` |

## Reproducing the evaluation

```bash
python scripts/verify_testset.py                       # every reference backed by the corpus
python scripts/run_eval.py retrieval                   # chunk sizes, k sweep
python scripts/run_eval.py retrievers                  # vector vs BM25 vs hybrid
python scripts/run_eval.py prompts                     # four prompt strategies
python scripts/run_eval.py rerank                      # with and without re-ranking
python scripts/run_eval.py guard                       # safety battery
python scripts/run_eval.py behaviour                   # unsafe and out-of-scope questions
python scripts/run_eval.py summary                     # aggregate into summary.json
python scripts/make_figures.py                         # docs/figures/*.png
python scripts/measure_latency.py                      # cache-off timings
```

Responses and judge scores are cached under `artifacts/cache/`, so a re-run costs
almost nothing. Stages take `--only <config>` to run one configuration at a time.

Kaggle notebook: https://www.kaggle.com/code/elsayedelmandoh/sds-rag-retrieval-bm25-vs-tfidf-product-headers - BM25 and TF-IDF retrieval over the ten SDS documents with and without product headers, scored on the 13-question evaluation set, run on Kaggle.

Weights & Biases: [sds-rag-retrieval-bm25-vs-tfidf-product-headers](https://forge.coreweave.com/wandb/elsayedelmandoh7/sds-rag-retrieval-bm25-vs-tfidf-product-headers) - the logged run.

## Known limits

- The evaluation set is 13 questions. It catches regressions; it is not a benchmark.
- The corpus is ten near-identical sheets from one product family, which is why
  product identity is the hard part of retrieval here.
- Generation and embeddings use the Gemini free tier, which paces the runs. A local
  Ollama setup would remove that constraint and change nothing else in the pipeline.
- `rag/guardrails.py` re-implements the Llama Guard 3 protocol on Gemini; it is not
  the Llama Guard model.
- Chainlit was the intended UI and does not import with current
  `chainlit`/`traceloop`/`opentelemetry-sdk` versions, so `app.py` ships
  dependency-free instead.

## Author

Developed by

* Elsayed Elmandoh - NLP/LLM Engineer - [elsayedelmandoh.github.io](https://elsayedelmandoh.github.io/)
