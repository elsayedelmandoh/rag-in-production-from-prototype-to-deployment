#!/usr/bin/env python3
"""Measure real per-stage latency with the response cache switched off.

Every other stage runs with a warm cache, which makes its latency numbers
meaningless: a cached generation returns in microseconds. This script clears the
cache path for the run and records what the pipeline actually costs.
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ["RAG_NO_LLM_CACHE"] = "1"

from rag.config import RESULTS_DIR  # noqa: E402
from rag.models import get_guard_llm, get_llm  # noqa: E402
from rag.pipeline import build_basic_graph, build_guarded_graph  # noqa: E402
from rag.runtime import load_assets  # noqa: E402

QUESTIONS = [
    "What is the relative density of STYRON 486M?",
    "What extinguishing media are suitable for a fire involving STYRON 486M?",
    "What should be done if molten STYRON 486M contacts the skin?",
    "Above what temperature should STYRON 6300 be avoided?",
    "What personal protective equipment is required when handling STYRON 486M?",
]


def main() -> int:
    assets = load_assets()
    llm = get_llm()
    guard = get_guard_llm()
    basic = build_basic_graph(llm, assets.store, k=3, chunks=assets.chunks)
    guarded = build_guarded_graph(llm, assets.store, guard_llm=guard, k=3, chunks=assets.chunks)

    out = []
    for graph, label in ((basic, "basic"), (guarded, "guarded")):
        for question in QUESTIONS:
            started = time.perf_counter()
            result = graph.invoke({"question": question})
            total = round((time.perf_counter() - started) * 1000, 1)
            row = {"config": label, "question": question, "total_ms": total, **result.get("timings", {})}
            out.append(row)
            print(f"  {label:8s} {total:7.0f} ms  {question[:50]}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "latency.json").write_text(json.dumps(out, indent=2) + "\n")
    for label in ("basic", "guarded"):
        totals = [r["total_ms"] for r in out if r["config"] == label]
        print(f"{label}: mean {statistics.mean(totals):.0f} ms, p95 {max(totals):.0f} ms over {len(totals)} questions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
