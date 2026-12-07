# Operational GenAI: From Pilot to Production

A working repository for moving a retrieval-augmented generation pipeline out of the prototype stage: the research notebooks that build the pieces one at a time, the package they feed, and the reference material behind the choices.

## What is here

| Path | What it is |
| --- | --- |
| `research/` | Six notebooks that build the pipeline up: `00-setup`, `01-understanding-rag-components`, `02-guardrails`, `03-prompt-engineering`, `04-context-engineering`, `05-automated-testing-with-ragas` |
| `src/` | The package the notebooks feed: `config/`, `utils/` and `__init__.py` |
| `docs/` | `16-types-of-rag.png`, a LangChain cheat sheet PDF, `notes.md` and `resources.md` |
| `prod-rag` | Submodule link to the production side; its files are not stored in this repository |
| `.gitignore` | Ignores for the project |

## Reading order

Start with `research/00-setup.ipynb` and go in order. The notebooks are the research trail: components, guardrails, prompt engineering, context engineering, and finally automated testing with Ragas, which is where the quality of an answer stops being a judgement call.

There is no single entry point and no requirements file at the root yet, so each notebook carries its own setup.

## Author

Developed by

* Elsayed Elmandoh - NLP/LLM Engineer - [elsayedelmandoh.github.io](https://elsayedelmandoh.github.io/)
