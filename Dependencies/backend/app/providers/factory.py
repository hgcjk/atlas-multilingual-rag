"""Build providers from settings. `PROVIDER_MODE=mock` swaps in deterministic fakes."""

from functools import lru_cache

from app.core.config import Settings, get_settings
from app.providers.base import EmbeddingProvider, LLMProvider, RerankerProvider
from app.providers.cloud import HTTPReranker, OpenAICompatibleEmbedding, OpenAICompatibleLLM
from app.providers.mock import MockEmbeddingProvider, MockLLMProvider, MockRerankerProvider


def build_llm(s: Settings) -> LLMProvider:
    if s.provider_mode == "mock":
        return MockLLMProvider()
    return OpenAICompatibleLLM(
        s.llm_api_base, s.llm_api_key, s.llm_model, s.provider_timeout,
        max_retries=s.provider_max_retries, backoff_base=s.provider_backoff_base,
    )


def build_embedding(s: Settings) -> EmbeddingProvider:
    if s.provider_mode == "mock":
        return MockEmbeddingProvider(dimension=s.embedding_dim)
    inner = OpenAICompatibleEmbedding(
        s.embedding_api_base, s.embedding_api_key, s.embedding_model, s.embedding_dim,
        s.provider_timeout, batch_size=s.embedding_batch_size,
        send_dimensions=s.embedding_send_dimensions,
        query_instruction=s.embedding_query_instruction,
        max_retries=s.provider_max_retries, backoff_base=s.provider_backoff_base,
    )
    from app.db.session import get_sessionmaker
    from app.providers.cached import CachedEmbeddingProvider

    return CachedEmbeddingProvider(
        inner=inner,
        session_factory=get_sessionmaker(),
        model_key=s.embedding_model,
    )


def build_reranker(s: Settings) -> RerankerProvider:
    if s.provider_mode == "mock":
        return MockRerankerProvider()
    return HTTPReranker(
        s.reranker_api_base, s.reranker_api_key, s.reranker_model, s.provider_timeout,
        max_retries=s.provider_max_retries, backoff_base=s.provider_backoff_base,
        path=s.reranker_path,
    )


@lru_cache
def get_llm() -> LLMProvider:
    return build_llm(get_settings())


@lru_cache
def get_embedding() -> EmbeddingProvider:
    return build_embedding(get_settings())


@lru_cache
def get_reranker() -> RerankerProvider:
    return build_reranker(get_settings())
