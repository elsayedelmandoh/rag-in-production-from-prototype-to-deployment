"""Evaluation: retrieval quality and answer quality (notebook 05).

Two layers, because they fail differently:

* retrieval metrics (recall@k, MRR) are computed locally against the gold section
  of each question, so a retrieval regression is visible without paying for a
  judge model;
* answer metrics come from Ragas (faithfulness and context recall), judged by the
  same model family the pipeline uses.

Ragas 0.4 exposes its metrics as objects you call directly, so the harness drives
them one row at a time and keeps every intermediate answer and context on disk.
"""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from rag.config import RESULTS_DIR

_judge = None


def judge_llm():
    """Build the Ragas judge once per process."""
    global _judge
    if _judge is None:
        from google import genai
        from ragas.llms import llm_factory

        from rag.config import settings

        client = genai.Client(api_key=settings.api_key)
        _judge = llm_factory(settings.llm_model, provider="google", client=client)
    return _judge


# --------------------------------------------------------------------------- #
# Retrieval metrics
# --------------------------------------------------------------------------- #
@dataclass
class RetrievalScore:
    hit: bool
    rank: int | None
    reciprocal_rank: float
    retrieved: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


def score_retrieval(docs, product: str, sections: list[int]) -> RetrievalScore:
    """Score a ranked list of chunks against the gold product and section(s)."""
    labels = [f"{d.metadata.get('product_name', '?')}/S{d.metadata.get('section_number', '?')}" for d in docs]
    for i, doc in enumerate(docs, start=1):
        if doc.metadata.get("product_name") == product and doc.metadata.get("section_number") in sections:
            return RetrievalScore(True, i, 1.0 / i, labels)
    return RetrievalScore(False, None, 0.0, labels)


def aggregate_retrieval(scores: list[RetrievalScore], k: int) -> dict:
    if not scores:
        return {"n": 0}
    hits = [1.0 if s.hit and (s.rank or 99) <= k else 0.0 for s in scores]
    return {
        "n": len(scores),
        "k": k,
        "recall": round(sum(hits) / len(hits), 4),
        "mrr": round(sum(s.reciprocal_rank for s in scores) / len(scores), 4),
    }


# --------------------------------------------------------------------------- #
# Answer metrics (Ragas)
# --------------------------------------------------------------------------- #
_judge_cache: dict[str, dict] | None = None
_judge_lock: asyncio.Lock | None = None
_last_judge_call = 0.0


async def _pace_judge() -> None:
    """Space judge calls the same way model calls are spaced.

    Ragas drives its own client, so it does not pass through the pipeline's
    limiter; without this a burst of judge calls trips the free tier's
    requests-per-minute quota and every score in the batch comes back empty.
    """
    global _judge_lock, _last_judge_call

    from rag.config import settings

    if _judge_lock is None:
        _judge_lock = asyncio.Lock()
    interval = 60.0 / max(1, settings.requests_per_minute)
    async with _judge_lock:
        wait = interval - (time.monotonic() - _last_judge_call)
        if wait > 0:
            await asyncio.sleep(wait)
        _last_judge_call = time.monotonic()


def _load_judge_cache() -> dict:
    global _judge_cache
    if _judge_cache is None:
        from rag.config import CACHE_DIR

        path = CACHE_DIR / "judge-scores.json"
        _judge_cache = json.loads(path.read_text()) if path.exists() else {}
    return _judge_cache


def _save_judge_cache() -> None:
    from rag.config import CACHE_DIR

    path = CACHE_DIR / "judge-scores.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_judge_cache or {}))


async def score_answer(question: str, answer: str, contexts: list[str], reference: str) -> dict:
    """Run the Ragas metrics for one row, returning NaN-free values."""
    import hashlib

    from ragas.metrics.collections import ContextRecall, Faithfulness

    cache = _load_judge_cache()
    key = hashlib.sha256(json.dumps([question, answer, contexts, reference], sort_keys=True).encode()).hexdigest()
    if key in cache:
        return cache[key]

    llm = judge_llm()
    out: dict = {}
    for name, metric, kwargs in (
        (
            "faithfulness",
            Faithfulness(llm=llm),
            {"user_input": question, "response": answer, "retrieved_contexts": contexts},
        ),
        (
            "context_recall",
            ContextRecall(llm=llm),
            {"user_input": question, "retrieved_contexts": contexts, "reference": reference},
        ),
    ):
        last_error = None
        for attempt in range(3):
            try:
                await _pace_judge()
                result = await metric.ascore(**kwargs)
                value = float(result.value)
                out[name] = None if value != value else round(value, 4)  # NaN -> None
                break
            except Exception as exc:  # noqa: BLE001 - recorded, not swallowed
                last_error = str(exc)[:300]
                await asyncio.sleep(2 * (attempt + 1))
        else:
            out[name] = None
            out[f"{name}_error"] = last_error
    if all(out.get(name) is not None for name in ("faithfulness", "context_recall")):
        cache[key] = out
        _save_judge_cache()
    return out


def score_answers(rows: list[dict], concurrency: int = 1) -> list[dict]:
    """Score many rows with bounded concurrency, preserving input order."""
    async def run() -> list[dict]:
        semaphore = asyncio.Semaphore(concurrency)

        async def one(row: dict) -> dict:
            async with semaphore:
                return await score_answer(
                    row["question"], row["answer"], row["contexts"], row["reference"]
                )

        return await asyncio.gather(*(one(r) for r in rows))

    return asyncio.run(run())


def mean(values: list[float | None]) -> float | None:
    clean = [v for v in values if v is not None]
    return round(sum(clean) / len(clean), 4) if clean else None


# --------------------------------------------------------------------------- #
# Result files: one JSON line per row so an interrupted run keeps its work.
# --------------------------------------------------------------------------- #
def results_path(stage: str) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return RESULTS_DIR / f"{stage}.jsonl"


def append_row(stage: str, row: dict) -> None:
    with results_path(stage).open("a") as fh:
        fh.write(json.dumps(row) + "\n")


def read_rows(stage: str) -> list[dict]:
    path = results_path(stage)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def reset(stage: str) -> None:
    path = results_path(stage)
    if path.exists():
        path.unlink()


def summarise(rows: list[dict]) -> dict:
    return {
        "n": len(rows),
        "faithfulness": mean([r.get("faithfulness") for r in rows]),
        "context_recall": mean([r.get("context_recall") for r in rows]),
        "recall_at_k": mean([r.get("recall") for r in rows]),
        "mrr": mean([r.get("mrr") for r in rows]),
        "latency_ms_mean": mean([r.get("latency_ms") for r in rows]),
    }


def timed(callable_, *args, **kwargs):
    started = time.perf_counter()
    result = callable_(*args, **kwargs)
    return result, round((time.perf_counter() - started) * 1000, 1)
