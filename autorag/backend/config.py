from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AUTORAG_", env_file=".env", extra="ignore")

    # Paths
    data_dir: Path = Path("data")
    index_dir: Path = Path("indexes")
    log_dir: Path = Path("logs")

    # Retrieval
    top_k: int = 8
    rerank_k: int = 20
    bm25_k: int = 30
    vector_k: int = 30

    # Self-healing
    max_retries: int = 2
    min_confidence: float = 0.62

    # Models
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    nli_model: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"

    # Generator backends
    generator_backend: Literal["transformers", "openai"] = "transformers"
    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"

    transformers_generator_model: str = "google/flan-t5-base"
    transformers_device: int = -1  # -1 CPU, >=0 CUDA device id

    # Caching
    redis_url: str = "redis://redis:6379/0"
    cache_ttl_seconds: int = 300

    # Limits
    max_context_tokens: int = 2500
    chunk_min_tokens: int = 200
    chunk_max_tokens: int = 500


settings = Settings()

