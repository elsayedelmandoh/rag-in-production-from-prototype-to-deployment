"""Central configuration.

Every knob the pipeline reads lives here so a run can be reproduced from one place
instead of from notebook cells. Values can be overridden with environment
variables (see ``.env.example``).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"
INDEX_DIR = ARTIFACTS_DIR / "index"
RESULTS_DIR = ARTIFACTS_DIR / "results"
CACHE_DIR = ARTIFACTS_DIR / "cache"
FIGURES_DIR = ROOT / "docs" / "figures"


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the pipeline."""

    # Models. The notebooks use Ollama (llama3.2 / nomic-embed-text / llama-guard3);
    # this build runs the same design on the Gemini API instead. See docs/architecture.md.
    llm_model: str = field(default_factory=lambda: _env("RAG_LLM_MODEL", "gemini-flash-lite-latest"))
    guard_model: str = field(default_factory=lambda: _env("RAG_GUARD_MODEL", "gemini-flash-lite-latest"))
    embedding_model: str = field(default_factory=lambda: _env("RAG_EMBEDDING_MODEL", "gemini-embedding-001"))
    embedding_dim: int = field(default_factory=lambda: _env_int("RAG_EMBEDDING_DIM", 768))

    # Chunking (notebook 01 / 04)
    chunk_size: int = field(default_factory=lambda: _env_int("RAG_CHUNK_SIZE", 1000))
    chunk_overlap: int = field(default_factory=lambda: _env_int("RAG_CHUNK_OVERLAP", 200))

    # Retrieval
    top_k: int = field(default_factory=lambda: _env_int("RAG_TOP_K", 3))
    rerank_candidates: int = field(default_factory=lambda: _env_int("RAG_RERANK_CANDIDATES", 5))
    bm25_weight: float = 0.3
    vector_weight: float = 0.7

    # Generation
    temperature: float = 0.0
    max_output_tokens: int = 512

    # Rate limiting for the free API tier: requests per minute, and retry budget.
    requests_per_minute: int = field(default_factory=lambda: _env_int("RAG_RPM", 15))
    embedding_requests_per_minute: int = field(default_factory=lambda: _env_int("RAG_EMBED_RPM", 8))
    max_retries: int = 5

    @property
    def api_key(self) -> str:
        key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError(
                "No API key found. Set GEMINI_API_KEY in the environment or in .env "
                "(copy .env.example). The pipeline will not fall back to a fake model."
            )
        return key


settings = Settings()
