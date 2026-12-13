# Notebooks to code

The six notebooks in `research/` were a workshop: each built a piece by hand and ended
by naming the module that piece belongs to. Those modules did not exist in the
repository, so the notebooks could not run past the first cells. This is the mapping,
and the places where the code had to differ.

| Notebook | Builds | Module |
| --- | --- | --- |
| `00-setup` | environment, Ollama model check | `rag/config.py`, `rag/models.py` |
| `01-understanding-rag-components` | PDF loading, 16-section split, chunking, embeddings, FAISS, first LangGraph | `rag/data_loader.py`, `rag/vectorstore.py`, `rag/pipeline.py` (`build_basic_graph`) |
| `02-guardrails` | Llama Guard 3 input and output screening, guarded graph | `rag/guardrails.py`, `rag/pipeline.py` (`build_guarded_graph`) |
| `03-prompt-engineering` | four prompt strategies, out-of-scope behaviour | `rag/prompts.py` |
| `04-context-engineering` | chunk sizes, k sweep, metadata filter, LLM re-ranking, hybrid retrieval | `rag/vectorstore.py`, `rag/pipeline.py` (`build_optimized_graph`) |
| `05-automated-testing-with-ragas` | test set generation, Ragas metrics, retriever comparison | `rag/evaluation.py`, `eval/testset.json`, `scripts/run_eval.py` |

## What differs, and why

**Backend.** The notebooks require a local Ollama server with `llama3.2`,
`nomic-embed-text` and `llama-guard3`. There is no GPU here, so generation and
embeddings run on the Gemini API and the guard is a re-implementation of Llama Guard's
protocol on the same model family.

**Corpus.** The notebooks read Covestro safety data sheets from `data/`, which was
never committed and cannot be downloaded from Covestro's portal by a script. The code
runs on ten public STYRON sheets instead. `docs/corpus.md` has the detail.

**Chunk header.** The notebooks index section bodies as they are. Measured here, that
makes every grade look alike to both retrievers, so chunks carry a
`[product | section]` header. `docs/results.md` section 2 has the before/after.

**Test set.** Notebook 05 generates its test set with Ragas' knowledge-graph synthesis,
which needs many judge calls per question. The evaluation here uses 13 hand-written
questions whose reference answers are checked against the named section by
`scripts/verify_testset.py`, so a reference cannot drift from the document it claims
to come from.

**Not carried over.** Notebook 04's metadata-filter demo and the mermaid graph
rendering are notebook illustrations rather than pipeline behaviour; the product filter
is available through document metadata if it is needed later.
