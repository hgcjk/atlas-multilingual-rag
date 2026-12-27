"""Application settings, loaded from environment variables / `.env`."""

from functools import lru_cache
from typing import Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

SILICONFLOW_BASE = "https://api.siliconflow.com/v1"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", populate_by_name=True
    )

    app_env: str = "dev"
    provider_mode: Literal["cloud", "mock"] = "mock"

    # Storage
    database_url: str = "postgresql+psycopg://atlas:atlas@localhost:5432/atlas"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_collection: str = "atlas_chunks"

    # Auth. "jwt": Bearer tokens from /api/auth/login (default). "dev": every request acts as
    # dev@local (local demos and scripts only, never in production).
    auth_mode: Literal["jwt", "dev"] = "jwt"
    # Must be set in .env outside tests; the default is only for local development.
    jwt_secret: str = "change-me-dev-only-secret-at-least-32-bytes"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60 * 24

    # Comma-separated list of allowed origins (Vue dev servers by default)
    cors_origins: str = (
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:8080,http://127.0.0.1:8080"
    )

    # LLM (DeepSeek). Key: LLM_API_KEY, else the DEEPSEEK_API_KEY environment variable.
    llm_api_base: str = "https://api.deepseek.com/v1"
    llm_api_key: str = Field(
        default="", validation_alias=AliasChoices("LLM_API_KEY", "DEEPSEEK_API_KEY")
    )
    llm_model: str = "deepseek-flash"

    # Embedding (SiliconFlow). Key: EMBEDDING_API_KEY, else SILICONFLOW_API_KEY.
    embedding_api_base: str = SILICONFLOW_BASE
    embedding_api_key: str = Field(
        default="", validation_alias=AliasChoices("EMBEDDING_API_KEY", "SILICONFLOW_API_KEY")
    )
    # International SiliconFlow has no BGE-M3; Qwen3-Embedding-8B truncated to 1024 dims (MRL)
    # keeps the Qdrant layout. On api.siliconflow.cn, BAAI/bge-m3 also works (set
    # EMBEDDING_SEND_DIMENSIONS=false, it does not accept the parameter).
    embedding_model: str = "Qwen/Qwen3-Embedding-8B"
    embedding_dim: int = 1024
    embedding_send_dimensions: bool = True
    # Prefix for query embeddings (Qwen3-Embedding recommends one). Empty = no prefix.
    embedding_query_instruction: str = (
        "Given a search query in any language, retrieve passages in any language that answer it"
    )
    embedding_batch_size: int = 32

    # Reranker (SiliconFlow). Key: RERANKER_API_KEY, else SILICONFLOW_API_KEY.
    reranker_api_base: str = SILICONFLOW_BASE
    reranker_api_key: str = Field(
        default="", validation_alias=AliasChoices("RERANKER_API_KEY", "SILICONFLOW_API_KEY")
    )
    reranker_model: str = "Qwen/Qwen3-Reranker-8B"
    # SiliconFlow / Jina / Cohere: "/rerank". Alibaba Model Studio (qwen3-rerank): "/reranks".
    reranker_path: str = "/rerank"

    # Answer judge (evaluation only). Must differ from LLM_MODEL. Empty base / key: use the
    # embedding service's (Alibaba Model Studio serves both with one key).
    judge_api_base: str = ""
    judge_api_key: str = ""
    judge_model: str = "qwen3.7-plus"

    # HTTP behaviour shared by all cloud providers
    provider_timeout: float = 60.0
    # Retries on 429 / 5xx / network errors, exponential backoff (honours Retry-After).
    provider_max_retries: int = 4
    provider_backoff_base: float = 1.0

    # Generation: refuse without calling the LLM when the best rerank score is below this.
    min_evidence_score: float = 0.35
    # Max evidence chunks put into the generation prompt.
    max_context_chunks: int = 6

    # BGE-M3 tokenizer.json (HuggingFace `tokenizers` format), used for token-based chunking and
    # the lexical channel. Relative paths are resolved from the backend/ directory.
    tokenizer_path: str = "assets/bge-m3/tokenizer.json"

    # Contextual chunk headers ("[Document: <title>]" before each chunk for embedding, lexical
    # vectors and reranking). Default on: +0.12 MRR dense-only; +0.03 on the full pipeline is
    # not conclusive (docs/experiments.md, sections 4 and 7). Changing it requires re-indexing.
    contextual_headers: bool = True

    # Where uploaded originals are kept (needed for retries). Relative to backend/.
    storage_dir: str = "data/uploads"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
