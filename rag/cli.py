"""Command line entry point.

    python -m rag.cli build-index [--chunk-size 1000]
    python -m rag.cli ask "What is the relative density of STYRON 486M?"
    python -m rag.cli ask "..." --retriever bm25 --guard --rerank --json
    python -m rag.cli info

`ask` prints the answer, the sources it used, and the latency of each stage, so a
result can be checked against the sheet it came from instead of trusted.
"""
from __future__ import annotations

import argparse
import json
import sys

from rag.config import settings


def _load(rebuild: bool = False):
    from rag.runtime import load_assets

    return load_assets(rebuild=rebuild)


def cmd_build_index(args) -> int:
    assets = _load(rebuild=True) if not args.keep else _load()
    print(
        f"index ready: {len(assets.documents)} sections, {len(assets.chunks)} chunks, "
        f"chunk_size={assets.chunk_size} overlap={assets.chunk_overlap}"
    )
    return 0


def cmd_info(args) -> int:
    assets = _load()
    products = sorted({d.metadata["product_name"] for d in assets.documents})
    print(f"documents: {len(assets.documents)} sections from {len(products)} safety data sheets")
    for product in products:
        print(f"  - {product}")
    print(f"chunks: {len(assets.chunks)} (chunk_size={assets.chunk_size}, overlap={assets.chunk_overlap})")
    print(f"models: llm={settings.llm_model} embeddings={settings.embedding_model} guard={settings.guard_model}")
    return 0


def cmd_ask(args) -> int:
    from rag.models import get_guard_llm, get_llm
    from rag.pipeline import build_basic_graph, build_guarded_graph, build_optimized_graph
    from rag.vectorstore import create_retriever

    assets = _load()
    llm = get_llm()
    retriever = create_retriever(args.retriever, assets.chunks, assets.store, k=args.k)

    if args.rerank:
        graph = build_optimized_graph(llm, assets.store, k=args.k, retriever=retriever, candidates=5)
    elif args.guard:
        graph = build_guarded_graph(llm, assets.store, guard_llm=get_guard_llm(), k=args.k, retriever=retriever)
    else:
        graph = build_basic_graph(llm, assets.store, k=args.k, retriever=retriever)

    result = graph.invoke({"question": args.question})

    if args.json:
        print(json.dumps({k: result.get(k) for k in ("question", "answer", "sources", "blocked", "timings")}, indent=2))
        return 0

    print(f"\nQ: {args.question}\n")
    print(result.get("answer", "").strip())
    print("\nSources:")
    for source in result.get("sources", []):
        print(f"  - {source['product']} | Section {source['section']}: {source['section_title']} ({source['source']})")
    if result.get("blocked"):
        print(f"\nBlocked: {result.get('block_reason')}")
    timings = result.get("timings") or {}
    if timings:
        print("\nTiming: " + ", ".join(f"{k.replace('_ms', '')}={v:.0f}ms" for k, v in timings.items()))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build-index", help="build the FAISS index from data/*.pdf")
    p_build.add_argument("--keep", action="store_true", help="reuse an existing index if present")
    p_build.set_defaults(func=cmd_build_index)

    p_info = sub.add_parser("info", help="show the loaded corpus and models")
    p_info.set_defaults(func=cmd_info)

    p_ask = sub.add_parser("ask", help="ask one question")
    p_ask.add_argument("question")
    p_ask.add_argument("--k", type=int, default=settings.top_k)
    p_ask.add_argument("--retriever", choices=["vector", "bm25", "hybrid"], default="hybrid")
    p_ask.add_argument("--guard", action="store_true", help="screen input and output")
    p_ask.add_argument("--rerank", action="store_true", help="retrieve 5 candidates and re-rank with the model")
    p_ask.add_argument("--json", action="store_true")
    p_ask.set_defaults(func=cmd_ask)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
