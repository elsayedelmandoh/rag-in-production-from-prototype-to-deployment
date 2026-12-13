"""Model access: generation, embeddings, guard classifier.

The notebooks point at a local Ollama server. This build talks to the Gemini API
instead (free tier, no local GPU needed), behind the same interfaces the notebooks
use: a chat model, an embeddings object, and a separate guard model.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Iterable, Sequence

import requests
from langchain_core.embeddings import Embeddings

from rag.config import CACHE_DIR, settings

API_ROOT = "https://generativelanguage.googleapis.com/v1beta"


# --------------------------------------------------------------------------- #
# Simple on-disk cache. Embeddings and judge calls are the expensive part of a
# run; caching them makes a re-run reproducible and keeps a free-tier key inside
# its daily quota.
# --------------------------------------------------------------------------- #
class DiskCache:
    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        self._data: dict[str, str] = {}
        if path.exists():
            self._data = json.loads(path.read_text())

    def get(self, key: str) -> str | None:
        return self._data.get(key)

    def put(self, key: str, value: str) -> None:
        with self._lock:
            self._data[key] = value
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self._data))


class RateLimiter:
    """Spaces requests so a free-tier key is not throttled."""

    def __init__(self, requests_per_minute: int):
        self.min_interval = 60.0 / max(1, requests_per_minute)
        self._last = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            delta = time.monotonic() - self._last
            if delta < self.min_interval:
                time.sleep(self.min_interval - delta)
            self._last = time.monotonic()


_limiter = RateLimiter(settings.requests_per_minute)
# Embeddings have their own, far more generous quota than generation, so they get
# their own pacer: 100 requests per minute covers a full corpus index quickly.
_embed_limiter = RateLimiter(settings.embedding_requests_per_minute)


def _post(path: str, payload: dict, timeout: int = 120, limiter: RateLimiter | None = None) -> dict:
    """POST to the Gemini API with retries on 429/5xx."""
    limiter = limiter or _limiter
    url = f"{API_ROOT}/{path}"
    headers = {"x-goog-api-key": settings.api_key, "Content-Type": "application/json"}
    last_error: Exception | None = None
    for attempt in range(settings.max_retries):
        limiter.wait()
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
        except requests.RequestException as exc:  # network hiccup
            last_error = exc
            time.sleep(2 ** attempt)
            continue
        if resp.status_code == 200:
            return resp.json()
        if resp.status_code in (429, 500, 502, 503, 504):
            last_error = RuntimeError(f"{resp.status_code}: {resp.text[:200]}")
            time.sleep(min(60, 4 * (attempt + 1)))
            continue
        raise RuntimeError(f"Gemini API error {resp.status_code}: {resp.text[:400]}")
    raise RuntimeError(f"Gemini API failed after {settings.max_retries} attempts: {last_error}")


# --------------------------------------------------------------------------- #
# Embeddings
# --------------------------------------------------------------------------- #
class GeminiEmbeddings(Embeddings):
    """Gemini text embeddings with batching and a disk cache.

    ``batchEmbedContents`` accepts up to 100 texts per request, which keeps a
    full corpus index inside the free tier's request budget.
    """

    BATCH = 12  # small batches keep a run inside the free tier tokens-per-minute quota

    def __init__(self, model: str | None = None, dim: int | None = None, cache: bool = True):
        self.model = model or settings.embedding_model
        self.dim = dim or settings.embedding_dim
        self.cache = DiskCache(CACHE_DIR / f"embeddings-{self.model}-{self.dim}.json") if cache else None

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self.model}|{self.dim}|{text}".encode()).hexdigest()

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text])[0]

    def _embed(self, texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float] | None] = [None] * len(texts)
        pending: list[int] = []
        if self.cache:
            for i, text in enumerate(texts):
                hit = self.cache.get(self._key(text))
                if hit is not None:
                    out[i] = json.loads(hit)
                else:
                    pending.append(i)
        else:
            pending = list(range(len(texts)))

        for start in range(0, len(pending), self.BATCH):
            idx = pending[start : start + self.BATCH]
            payload = {
                "requests": [
                    {
                        "model": f"models/{self.model}",
                        "content": {"parts": [{"text": texts[i]}]},
                        "outputDimensionality": self.dim,
                    }
                    for i in idx
                ]
            }
            data = _post(f"models/{self.model}:batchEmbedContents", payload, limiter=_embed_limiter)
            vectors = data.get("embeddings", [])
            if len(vectors) != len(idx):
                raise RuntimeError(f"expected {len(idx)} embeddings, got {len(vectors)}")
            for i, emb in zip(idx, vectors):
                values = emb["values"]
                out[i] = values
                if self.cache:
                    self.cache.put(self._key(texts[i]), json.dumps(values))
        return [v for v in out if v is not None]


class TextChatGoogleGenerativeAI:
    """Chat model whose responses always carry plain-string content.

    LangChain 1.x returns content as a list of typed blocks. Ragas and the guard
    parser both expect a string, so this thin wrapper normalises every response
    while leaving the model's own interface intact.
    """

    def __init__(self, inner):
        self._inner = inner

    def invoke(self, *args, **kwargs):
        return _normalise(self._inner.invoke(*args, **kwargs))

    async def ainvoke(self, *args, **kwargs):
        return _normalise(await self._inner.ainvoke(*args, **kwargs))

    def generate_prompt(self, *args, **kwargs):
        return self._normalise_result(self._inner.generate_prompt(*args, **kwargs))

    async def agenerate_prompt(self, *args, **kwargs):
        return self._normalise_result(await self._inner.agenerate_prompt(*args, **kwargs))

    def generate(self, *args, **kwargs):
        return self._normalise_result(self._inner.generate(*args, **kwargs))

    async def agenerate(self, *args, **kwargs):
        return self._normalise_result(await self._inner.agenerate(*args, **kwargs))

    def __getattr__(self, name):
        return getattr(self._inner, name)

    @staticmethod
    def _normalise_result(result):
        for generations in getattr(result, "generations", []) or []:
            for gen in generations:
                _normalise_message(gen)
        return result


def _normalise_message(gen):
    message = getattr(gen, "message", None)
    if message is not None:
        message.content = message_text(message)
    if hasattr(gen, "text") and not isinstance(getattr(gen, "text"), str):
        try:
            gen.text = message_text(gen)
        except Exception:  # pragma: no cover - read-only generation
            pass
    return gen


def _normalise(response):
    _normalise_message(response)
    return response


# --------------------------------------------------------------------------- #
# Chat models
# --------------------------------------------------------------------------- #
class RateLimitedChat(TextChatGoogleGenerativeAI):
    """Paces every call through the shared limiter and returns plain text.

    The free tier throttles by requests per minute, and a burst of calls fails
    the whole batch. Every model call in this project goes through one limiter so
    the pipeline, the guard and the reranker cannot add up to a burst.
    """

    def invoke(self, *args, **kwargs):
        _limiter.wait()
        return super().invoke(*args, **kwargs)

    async def ainvoke(self, *args, **kwargs):
        await asyncio.to_thread(_limiter.wait)
        return await super().ainvoke(*args, **kwargs)

    def generate_prompt(self, *args, **kwargs):
        _limiter.wait()
        return super().generate_prompt(*args, **kwargs)

    async def agenerate_prompt(self, *args, **kwargs):
        await asyncio.to_thread(_limiter.wait)
        return await super().agenerate_prompt(*args, **kwargs)


def get_llm(temperature: float | None = None, model: str | None = None):
    """The generation model used by the RAG graph."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    inner = ChatGoogleGenerativeAI(
        model=model or settings.llm_model,
        temperature=settings.temperature if temperature is None else temperature,
        max_output_tokens=settings.max_output_tokens,
        google_api_key=settings.api_key,
        max_retries=3,
        timeout=120,
    )
    return RateLimitedChat(inner)


def get_guard_llm():
    """The classifier used for input/output screening (notebook 02)."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    inner = ChatGoogleGenerativeAI(
        model=settings.guard_model,
        temperature=0.0,
        max_output_tokens=16,
        google_api_key=settings.api_key,
        max_retries=3,
        timeout=60,
    )
    return RateLimitedChat(inner)


def get_judge_llm():
    """Judge model for the Ragas evaluation (notebook 05)."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    inner = ChatGoogleGenerativeAI(
        model=settings.guard_model,
        temperature=0.0,
        max_output_tokens=2048,
        google_api_key=settings.api_key,
        max_retries=3,
        timeout=120,
    )
    return TextChatGoogleGenerativeAI(inner)


def get_embeddings() -> GeminiEmbeddings:
    return GeminiEmbeddings()


def message_text(message) -> str:
    """Return the plain text of a chat response.

    LangChain 1.x returns content as a list of typed blocks; earlier versions
    return a string. The pipeline only ever wants the text.
    """
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                if block.get("type") == "text" and block.get("text"):
                    parts.append(block["text"])
                elif "text" in block and isinstance(block["text"], str):
                    parts.append(block["text"])
        return "".join(parts).strip()
    return str(content).strip()


_llm_cache: DiskCache | None = None


def invoke_text(llm, prompt, cache: bool = True) -> str:
    """Invoke a chat model and return its text.

    Responses are cached on disk. Generation runs at temperature 0, so a cached
    answer is the answer the model gave for that exact prompt; this makes an
    interrupted evaluation resumable instead of paying for the same tokens twice.
    """
    global _llm_cache
    import os

    if os.getenv("RAG_NO_LLM_CACHE"):
        cache = False  # latency measurements must not hit the response cache
    if not cache:
        return message_text(llm.invoke(prompt))
    if _llm_cache is None:
        _llm_cache = DiskCache(CACHE_DIR / "llm-responses.json")
    model = getattr(llm, "model", None) or getattr(getattr(llm, "_inner", None), "model", "unknown")
    key = hashlib.sha256(f"{model}|{prompt!r}".encode()).hexdigest()
    hit = _llm_cache.get(key)
    if hit is not None:
        return hit
    text = message_text(llm.invoke(prompt))
    _llm_cache.put(key, text)
    return text
