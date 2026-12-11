"""
Central configuration for the Hybrid Enterprise Intelligence system.

Every tunable value lives here so that (a) the paper can quote exact numbers and
(b) the sensitivity / ablation experiments can override them from one place.

Values are read from environment variables (see .env.example) with sensible
defaults, so the system runs out-of-the-box in MOCK mode without any external
service.  For a real deployment, point the endpoints at your LM Studio server.

Reviewer mapping:
  * R1.2  -> the router weights (ALPHA/BETA/GAMMA/TAU/DELTA) are defined here.
  * R1.4  -> the RAG hyperparameters (chunk size, overlap, top-k, ...) are here.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from typing import Dict, List


def _get_bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


def _get_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _get_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


@dataclass
class Settings:
    # ---- Local inference (LM Studio, OpenAI-compatible API) -----------------
    llm_base_url: str = os.getenv("LLM_BASE_URL", "http://localhost:1234/v1")
    llm_api_key: str = os.getenv("LLM_API_KEY", "lm-studio")  # LM Studio ignores the value
    llm_model: str = os.getenv("LLM_MODEL", "gemma-3n-e4b")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-nomic-embed-text-v1.5")
    request_timeout_s: int = _get_int("REQUEST_TIMEOUT_S", 120)

    # MOCK mode: when True, the LLM and embedding calls return deterministic,
    # offline responses so the whole system (and the tests) run with no server.
    mock_llm: bool = _get_bool("MOCK_LLM", True)

    # ---- RAG hyperparameters (R1.4) -----------------------------------------
    chunk_size: int = _get_int("CHUNK_SIZE", 512)          # tokens (approx by words here)
    chunk_overlap: float = _get_float("CHUNK_OVERLAP", 0.15)  # fraction of chunk_size
    embedding_dim: int = _get_int("EMBEDDING_DIM", 768)
    retrieval_top_k: int = _get_int("RETRIEVAL_TOP_K", 10)   # candidates from ANN search
    rerank_top_n: int = _get_int("RERANK_TOP_N", 4)          # kept after cross-encoder
    rerank_threshold: float = _get_float("RERANK_THRESHOLD", 0.0)  # min rerank score
    similarity_metric: str = os.getenv("SIMILARITY_METRIC", "cosine")  # cosine | dot
    reranker_model: str = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

    # ---- Deterministic router weights (R1.2) --------------------------------
    # score_sql(q) = ALPHA*kw + BETA*schema - GAMMA*doc ; route to SQL if >= TAU.
    router_alpha: float = _get_float("ROUTER_ALPHA", 1.0)
    router_beta: float = _get_float("ROUTER_BETA", 1.0)
    router_gamma: float = _get_float("ROUTER_GAMMA", 1.0)
    router_tau: float = _get_float("ROUTER_TAU", 0.5)
    router_delta: float = _get_float("ROUTER_DELTA", 0.15)  # ambiguity band for fallback

    # Lexical cues for the router (kept explicit and auditable on purpose).
    sql_keywords: List[str] = field(default_factory=lambda: [
        "total", "sum", "average", "avg", "mean", "count", "how many", "number of",
        "top", "highest", "lowest", "maximum", "max", "minimum", "min", "rank",
        "per", "each", "group", "between", "trend", "over time", "growth",
        "percentage", "ratio", "compare", "more than", "less than", "greater",
        "revenue", "sales", "rows", "columns", "records", "table",
    ])
    doc_keywords: List[str] = field(default_factory=lambda: [
        "explain", "describe", "summarize", "summarise", "summary", "what is",
        "why", "how does", "policy", "procedure", "guideline", "clause",
        "according to", "document", "report says", "state", "definition",
        "overview", "purpose", "responsibilities",
    ])

    # ---- Storage paths ------------------------------------------------------
    data_dir: str = os.getenv("DATA_DIR", "data")
    workspaces_dir: str = os.getenv("WORKSPACES_DIR", os.path.join("data", "workspaces"))
    results_dir: str = os.getenv("RESULTS_DIR", "results")

    # ---- API ---------------------------------------------------------------
    api_host: str = os.getenv("API_HOST", "0.0.0.0")
    api_port: int = _get_int("API_PORT", 8000)

    def as_dict(self) -> Dict:
        return asdict(self)


# A single shared instance imported across the codebase.
settings = Settings()
