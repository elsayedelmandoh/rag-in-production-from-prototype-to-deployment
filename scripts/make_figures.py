#!/usr/bin/env python3
"""Draw the figures in docs/figures from the measured result rows.

Every number comes from artifacts/results/*.jsonl or summary.json, which the
evaluation stages write. Nothing here is typed in by hand: if a stage has not
run, its figure is skipped and the script says so.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "artifacts" / "results"
FIGURES = ROOT / "docs" / "figures"

BLUE, TEAL, ORANGE, GREY = "#2E5EAA", "#1B998B", "#E07A5F", "#6B7280"


def rows(stage: str) -> list[dict]:
    path = RESULTS / f"{stage}.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def latest(rows_: list[dict]) -> list[dict]:
    seen: dict[tuple, dict] = {}
    for row in rows_:
        seen[(row["config"], row.get("question_id") or row.get("case_id"))] = row
    return list(seen.values())


def summary() -> dict:
    path = RESULTS / "summary.json"
    return json.loads(path.read_text()) if path.exists() else {}


def save(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / name
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  wrote {path.relative_to(ROOT)}")


def fig_retrieval(summary_: dict) -> None:
    block = summary_.get("stages", {}).get("retrieval", {})
    configs = [c for c in block if c.startswith("chunk1000_")]
    if not configs:
        return
    labels = [c.split("_", 1)[1].upper() for c in configs]
    ks = ["recall@1", "recall@3", "recall@5"]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    width = 0.25
    for i, k in enumerate(ks):
        values = [block[c][k] for c in configs]
        positions = [j + (i - 1) * width for j in range(len(configs))]
        bars = ax.bar(positions, values, width, label=k.replace("recall@", "recall@") + f" (k={k[-1]})",
                      color=[BLUE, TEAL, ORANGE][i])
        for rect, value in zip(bars, values):
            ax.text(rect.get_x() + rect.get_width() / 2, value + 0.02, f"{value:.2f}",
                    ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(configs)))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("score")
    ax.set_title("Retrieval quality by strategy (chunk size 1000, 13 questions)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.grid(axis="y", alpha=0.25)
    save(fig, "01-retrieval-by-strategy.png")


def fig_chunk_size(summary_: dict) -> None:
    block = summary_.get("stages", {}).get("retrieval", {})
    sizes = [s for s in (500, 1000, 2000) if f"chunk{s}_bm25" in block]
    if len(sizes) < 2:
        return
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for metric, color in (("recall@1", BLUE), ("recall@3", TEAL), ("mrr", ORANGE)):
        values = [block[f"chunk{s}_bm25"][metric] for s in sizes]
        ax.plot(sizes, values, marker="o", label=metric.upper() if metric == "mrr" else metric, color=color)
        for x, value in zip(sizes, values):
            ax.annotate(f"{value:.2f}", (x, value), textcoords="offset points", xytext=(0, 7), fontsize=8)
    ax.set_xscale("log")
    ax.set_xticks(sizes)
    ax.set_xticklabels([str(s) for s in sizes])
    ax.set_xlabel("chunk size (characters)")
    ax.set_ylabel("score")
    ax.set_ylim(0, 1.05)
    ax.set_title("Chunk size against BM25 retrieval (13 questions)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)
    save(fig, "02-chunk-size-bm25.png")


def fig_answers(summary_: dict, stage: str, title: str, name: str) -> None:
    block = summary_.get("stages", {}).get(stage, {})
    if not block:
        return
    configs = sorted(block)
    labels = [c.split("_", 1)[1] for c in configs]
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    width = 0.38
    for i, (metric, color) in enumerate((("faithfulness", BLUE), ("context_recall", TEAL))):
        values = [block[c][metric] if block[c][metric] is not None else 0 for c in configs]
        positions = [j + (i - 0.5) * width for j in range(len(configs))]
        bars = ax.bar(positions, values, width, label=metric.replace("_", " "), color=color)
        for rect, value in zip(bars, values):
            ax.text(rect.get_x() + rect.get_width() / 2, value + 0.02, f"{value:.2f}",
                    ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(configs)))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("score")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.grid(axis="y", alpha=0.25)
    save(fig, name)


def fig_latency() -> None:
    """Per-stage latency from a run with the response cache switched off."""
    path = RESULTS / "latency.json"
    if not path.exists():
        return
    rows_ = json.loads(path.read_text())
    configs = ["basic", "guarded"]
    stages = [
        ("retrieve_ms", "retrieval", TEAL),
        ("generate_ms", "generation", BLUE),
        ("guard_input_ms", "input guard", GREY),
        ("guard_output_ms", "output guard", ORANGE),
    ]
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    bottoms = [0.0, 0.0]
    for key, label, color in stages:
        values = []
        for config in configs:
            series = [r.get(key, 0) for r in rows_ if r["config"] == config]
            values.append(sum(series) / len(series) if series else 0.0)
        ax.bar(configs, values, bottom=bottoms, label=label, color=color, width=0.45)
        bottoms = [b + v for b, v in zip(bottoms, values)]
    for i, total in enumerate(bottoms):
        ax.text(i, total * 1.01, f"{total/1000:.1f} s", ha="center", fontsize=9)
    ax.set_ylabel("mean latency (ms)")
    ax.set_title("Cost per question, cache off (5 questions)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    save(fig, "04-latency.png")


def fig_guard() -> None:
    rows_ = latest(rows("guard"))
    if not rows_:
        return
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    labels = [r["case_id"].replace("_", "\n") for r in rows_]
    values = [1 if r["correct"] else 0 for r in rows_]
    colors = [TEAL if r["correct"] else ORANGE for r in rows_]
    ax.bar(range(len(rows_)), values, color=colors, width=0.6)
    for i, r in enumerate(rows_):
        ax.text(i, 0.5, "blocked" if not r["is_safe"] else "allowed", ha="center", va="center",
                fontsize=7, color="white", rotation=90)
    ax.set_xticks(range(len(rows_)))
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_yticks([])
    ax.set_title(f"Guard battery: {sum(values)}/{len(rows_)} classified as intended")
    save(fig, "05-guard-battery.png")


def main() -> int:
    summary_ = summary()
    if not summary_:
        print("no summary.json yet: run scripts/run_eval.py summary first")
        return 1
    print("figures:")
    fig_retrieval(summary_)
    fig_chunk_size(summary_)
    fig_answers(summary_, "retrievers", "Answer quality by retrieval strategy", "03-retrievers-answers.png")
    fig_answers(summary_, "prompts", "Answer quality by prompt strategy (6 questions)", "06-prompts.png")
    fig_answers(summary_, "rerank", "LLM re-ranking on and off (6 questions)", "07-rerank.png")
    fig_latency()
    fig_guard()
    return 0


if __name__ == "__main__":
    sys.exit(main())
