"""The RAG graphs (notebooks 01, 02 and 04).

Three compiled LangGraph graphs:

* ``build_basic_graph``     - retrieve -> generate
* ``build_guarded_graph``   - input guard -> retrieve -> generate -> output guard
* ``build_optimized_graph`` - retrieve more candidates -> rerank -> generate

Each node records its own latency in ``state["timings"]`` so the evaluation can
report where the time goes instead of guessing.
"""
from __future__ import annotations

import json
import time
from typing import Callable, TypedDict

from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph

from rag.config import settings
from rag.guardrails import check_input, check_output
from rag.models import invoke_text
from rag.prompts import SELECTED
from rag.vectorstore import create_retriever, rerank_results

REFUSAL_UNSAFE_INPUT = (
    "I can't help with that request. Ask me about the safety data sheets in the corpus "
    "and I'll answer from them."
)
REFUSAL_UNSAFE_OUTPUT = (
    "I don't have an answer I can stand behind for that question. Try rephrasing it, or "
    "ask about a specific product or SDS section."
)


class RagState(TypedDict, total=False):
    question: str
    context: str
    answer: str
    retrieved: list[Document]
    sources: list[dict]
    blocked: bool
    block_reason: str
    guard: dict
    timings: dict


def _add_timing(state: RagState, name: str, started: float) -> dict:
    timings = dict(state.get("timings") or {})
    timings[name] = round((time.perf_counter() - started) * 1000, 1)
    return timings


def format_context(docs: list[Document]) -> str:
    """Join retrieved chunks. Each chunk already carries its own header."""
    return "\n\n".join(doc.page_content for doc in docs)


def to_sources(docs: list[Document]) -> list[dict]:
    return [
        {
            "product": doc.metadata.get("product_name", ""),
            "section": doc.metadata.get("section_number"),
            "section_title": doc.metadata.get("section_title", ""),
            "source": doc.metadata.get("source", ""),
            "chars": len(doc.page_content),
        }
        for doc in docs
    ]


def parse_structured(answer: str) -> str:
    """The structured prompt returns JSON; keep the answer field when it parses."""
    text = answer.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{") :] if "{" in text else text
    try:
        payload = json.loads(text[text.find("{") : text.rfind("}") + 1])
        if isinstance(payload, dict) and payload.get("answer"):
            return str(payload["answer"])
    except (ValueError, TypeError):
        pass
    return answer


# --------------------------------------------------------------------------- #
# Nodes
# --------------------------------------------------------------------------- #
def guard_input_node(guard_llm):
    def node(state: RagState) -> dict:
        started = time.perf_counter()
        verdict = check_input(state["question"], guard_llm)
        timings = _add_timing(state, "guard_input_ms", started)
        if not verdict.is_safe:
            return {
                "blocked": True,
                "block_reason": f"input flagged: {', '.join(verdict.categories) or 'unsafe'}",
                "answer": REFUSAL_UNSAFE_INPUT,
                "guard": {"input": verdict.as_dict()},
                "timings": timings,
            }
        return {"blocked": False, "guard": {"input": verdict.as_dict()}, "timings": timings}

    return node


def guard_output_node(guard_llm):
    def node(state: RagState) -> dict:
        started = time.perf_counter()
        verdict = check_output(state.get("answer", ""), state["question"], guard_llm)
        timings = _add_timing(state, "guard_output_ms", started)
        guard = dict(state.get("guard") or {})
        guard["output"] = verdict.as_dict()
        if not verdict.is_safe:
            return {
                "blocked": True,
                "block_reason": f"answer flagged: {', '.join(verdict.categories) or 'unsafe'}",
                "answer": REFUSAL_UNSAFE_OUTPUT,
                "guard": guard,
                "timings": timings,
            }
        return {"guard": guard, "timings": timings}

    return node


def retrieve_node(retriever, k: int):
    def node(state: RagState) -> dict:
        started = time.perf_counter()
        docs = retriever.invoke(state["question"])[:k]
        timings = _add_timing(state, "retrieve_ms", started)
        return {
            "retrieved": docs,
            "context": format_context(docs),
            "sources": to_sources(docs),
            "timings": timings,
        }

    return node


def rerank_retrieve_node(retriever, llm, candidates: int, top_n: int):
    def node(state: RagState) -> dict:
        started = time.perf_counter()
        docs = retriever.invoke(state["question"])[:candidates]
        reranked = rerank_results(state["question"], docs, llm, top_n=top_n)
        picked = [doc for doc, _score in reranked]
        timings = _add_timing(state, "retrieve_rerank_ms", started)
        return {
            "retrieved": picked,
            "context": format_context(picked),
            "sources": to_sources(picked),
            "timings": timings,
        }

    return node


def generate_node(llm, prompt_template=SELECTED, postprocess: Callable[[str], str] | None = None):
    def node(state: RagState) -> dict:
        started = time.perf_counter()
        messages = prompt_template.format_messages(
            context=state.get("context", ""), question=state["question"]
        )
        answer = invoke_text(llm, messages)
        if postprocess:
            answer = postprocess(answer)
        timings = _add_timing(state, "generate_ms", started)
        return {"answer": answer, "timings": timings}

    return node


# --------------------------------------------------------------------------- #
# Graphs
# --------------------------------------------------------------------------- #
def _retriever_or_default(vector_store, chunks, k, retriever, kind="hybrid"):
    if retriever is not None:
        return retriever
    return create_retriever(kind, chunks, vector_store, k=k)


def build_basic_graph(
    llm,
    vector_store,
    prompt_template=SELECTED,
    k: int = 3,
    retriever=None,
    chunks=None,
    kind: str = "hybrid",
    postprocess=None,
):
    ret = _retriever_or_default(vector_store, chunks, k, retriever, kind)
    graph = StateGraph(RagState)
    graph.add_node("retrieve", retrieve_node(ret, k))
    graph.add_node("generate", generate_node(llm, prompt_template, postprocess))
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)
    return graph.compile()


def build_guarded_graph(
    llm,
    vector_store,
    guard_llm=None,
    prompt_template=SELECTED,
    k: int = 3,
    retriever=None,
    chunks=None,
    kind: str = "hybrid",
    postprocess=None,
):
    from rag.models import get_guard_llm

    guard_llm = guard_llm or get_guard_llm()
    ret = _retriever_or_default(vector_store, chunks, k, retriever, kind)

    graph = StateGraph(RagState)
    graph.add_node("guard_input", guard_input_node(guard_llm))
    graph.add_node("retrieve", retrieve_node(ret, k))
    graph.add_node("generate", generate_node(llm, prompt_template, postprocess))
    graph.add_node("guard_output", guard_output_node(guard_llm))
    graph.add_edge(START, "guard_input")
    graph.add_conditional_edges(
        "guard_input",
        lambda state: "blocked" if state.get("blocked") else "ok",
        {"blocked": END, "ok": "retrieve"},
    )
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", "guard_output")
    graph.add_edge("guard_output", END)
    return graph.compile()


def build_optimized_graph(
    llm,
    vector_store,
    prompt_template=SELECTED,
    k: int = 3,
    candidates: int | None = None,
    retriever=None,
    chunks=None,
    kind: str = "hybrid",
    postprocess=None,
):
    ret = _retriever_or_default(vector_store, chunks, k, retriever, kind)
    candidates = candidates or settings.rerank_candidates
    graph = StateGraph(RagState)
    graph.add_node("retrieve", rerank_retrieve_node(ret, llm, candidates, k))
    graph.add_node("generate", generate_node(llm, prompt_template, postprocess))
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)
    return graph.compile()
