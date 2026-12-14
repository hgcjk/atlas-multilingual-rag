"""Offline tests for retrieval latency improvements: parallel calls and caching."""

from __future__ import annotations

import asyncio
import time
import warnings
from dataclasses import dataclass
from uuid import UUID

import pytest
from qdrant_client import QdrantClient
from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from tokenizers import Tokenizer

from app.core.config import Settings
from app.db.base import Base
from app.ingestion.pipeline import IngestionService
from app.models import Document, User, Workspace
from app.providers.base import EmbeddingResult, RerankerProvider
from app.providers.mock import (
    MockEmbeddingProvider,
    MockLLMProvider,
    MockRerankerProvider,
)
from app.retrieval.cache import TTLCache
from app.retrieval.models import SearchOptions
from app.retrieval.retriever import Retriever
from app.storage import InMemoryFileStore
from app.vectorstore.qdrant_store import ensure_collection
from tests.helpers import build_pdf, build_tokenizer

warnings.filterwarnings("ignore", message="Payload indexes have no effect")

FR_PAGE_1 = (
    "La bibliotheque municipale conserve des archives anciennes sur la gastronomie francaise."
)
FR_PAGE_2 = "Les jardins botaniques cultivent des plantes rares dans la vallee."
EN_PAGE_1 = "Quantum computing requires careful error correction and stable qubits."
EN_PAGE_2 = "Database systems preserve consistency across concurrent transactions."

EN_QUANTUM_QUERY = "Please explain why quantum computing requires careful error correction"
EN_GASTRONOMIE_QUERY = "Please explain the importance of gastronomie in modern kitchens"
FR_PLANT_QUERY = "Expliquez les jardins botaniques qui cultivent des plantes rares dans la vallee"

QUERIES = (EN_QUANTUM_QUERY, EN_GASTRONOMIE_QUERY, FR_PLANT_QUERY)
DOCUMENTS = (FR_PAGE_1, FR_PAGE_2, EN_PAGE_1, EN_PAGE_2)


class FakeClock:
    """Controllable monotonic clock for cache tests."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class CountingSlowEmbeddingProvider(MockEmbeddingProvider):
    """Embedding provider that records calls and can simulate network latency."""

    def __init__(self, dimension: int = 16, delay: float = 0.0) -> None:
        super().__init__(dimension=dimension)
        self.calls: list[list[str]] = []
        self._delay = delay

    async def embed_query(self, texts: list[str]) -> list[EmbeddingResult]:
        self.calls.append(list(texts))
        if self._delay:
            await asyncio.sleep(self._delay)
        return await super().embed_query(texts)


class CountingSlowLLMProvider(MockLLMProvider):
    """LLM provider that records translation calls and can simulate latency."""

    def __init__(self, delay: float = 0.0) -> None:
        self.calls: list[tuple[str, list[str]]] = []
        self._delay = delay

    async def translate_query(self, query: str, target_languages: list[str]) -> dict[str, str]:
        self.calls.append((query, list(target_languages)))
        if self._delay:
            await asyncio.sleep(self._delay)
        return await super().translate_query(query, target_languages)


class FailOnceLLMProvider(MockLLMProvider):
    """LLM provider whose first translation fails, then succeeds."""

    def __init__(self) -> None:
        self.calls = 0
        self.should_fail = True

    async def translate_query(self, query: str, target_languages: list[str]) -> dict[str, str]:
        self.calls += 1
        if self.should_fail:
            raise RuntimeError("translation unavailable")
        return await super().translate_query(query, target_languages)


@dataclass
class RetrievalEnv:
    session_factory: sessionmaker
    qdrant: QdrantClient
    settings: Settings
    tokenizer: Tokenizer
    workspace_id: UUID
    fr_document_id: UUID
    en_document_id: UUID

    def make_retriever(
        self,
        *,
        embedder: MockEmbeddingProvider | None = None,
        llm: MockLLMProvider | None = None,
        reranker: RerankerProvider | None = None,
        embedding_cache: TTLCache | None = None,
        translation_cache: TTLCache | None = None,
    ) -> Retriever:
        return Retriever(
            session_factory=self.session_factory,
            qdrant=self.qdrant,
            embedder=embedder or MockEmbeddingProvider(dimension=16),
            llm=llm or MockLLMProvider(),
            reranker=reranker or MockRerankerProvider(),
            tokenizer=self.tokenizer,
            settings=self.settings,
            embedding_cache=embedding_cache,
            translation_cache=translation_cache,
        )


@pytest.fixture
async def env() -> RetrievalEnv:
    engine: Engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, expire_on_commit=False)
    settings = Settings(embedding_dim=16, qdrant_collection="test_retrieval_latency")
    qdrant = QdrantClient(":memory:")
    ensure_collection(qdrant, settings)
    embedder = MockEmbeddingProvider(dimension=16)

    tokenizer_texts = list(DOCUMENTS) + list(QUERIES)
    tokenizer_texts += [
        f"[{language}] {query}" for query in QUERIES for language in ("en", "fr")
    ]
    tokenizer = build_tokenizer([text.lower() for text in tokenizer_texts])

    file_store = InMemoryFileStore()
    with session_factory() as session:
        user = User(email="retrieval-latency-owner@example.com")
        workspace = Workspace(owner=user, name="main")
        session.add_all([user, workspace])
        session.commit()
        owner_id = user.id
        workspace_id = workspace.id

    service = IngestionService(
        session_factory=session_factory,
        qdrant=qdrant,
        embedder=embedder,
        tokenizer=tokenizer,
        file_store=file_store,
        settings=settings,
        max_tokens=12,
        overlap_tokens=0,
    )

    async def ingest(filename: str, pages: list) -> UUID:
        document, created = service.register_upload(
            workspace_id, owner_id, filename, build_pdf(pages)
        )
        assert created is True
        await service.process(document.id)
        with session_factory() as session:
            stored = session.get(Document, document.id)
            assert stored is not None
            assert stored.status == "indexed", stored.error
        return document.id

    fr_document_id = await ingest(
        "french_guide.pdf",
        [[(FR_PAGE_1, "helv")], [(FR_PAGE_2, "helv")]],
    )
    en_document_id = await ingest(
        "english_notes.pdf",
        [[(EN_PAGE_1, "helv")], [(EN_PAGE_2, "helv")]],
    )

    return RetrievalEnv(
        session_factory=session_factory,
        qdrant=qdrant,
        settings=settings,
        tokenizer=tokenizer,
        workspace_id=workspace_id,
        fr_document_id=fr_document_id,
        en_document_id=en_document_id,
    )


def test_ttl_cache_expires_entries() -> None:
    clock = FakeClock()
    cache: TTLCache[int] = TTLCache(maxsize=4, ttl_seconds=10, clock=clock)
    cache.set("a", 1)
    assert cache.get("a") == 1
    assert len(cache) == 1

    clock.now = 9.9
    assert cache.get("a") == 1

    clock.now = 10.0
    assert cache.get("a") is None
    assert len(cache) == 0


def test_ttl_cache_evicts_least_recently_used() -> None:
    cache: TTLCache[int] = TTLCache(maxsize=2, ttl_seconds=100, clock=FakeClock())
    cache.set("a", 1)
    cache.set("b", 2)

    assert cache.get("a") == 1
    cache.set("c", 3)

    assert cache.get("b") is None
    assert cache.get("a") == 1
    assert cache.get("c") == 3
    assert len(cache) == 2


def test_ttl_cache_clear() -> None:
    cache: TTLCache[int] = TTLCache(maxsize=4, ttl_seconds=100, clock=FakeClock())
    cache.set("a", 1)
    cache.set("b", 2)
    assert len(cache) == 2

    cache.clear()

    assert len(cache) == 0
    assert cache.get("a") is None
    cache.set("c", 3)
    assert cache.get("c") == 3


async def test_dense_embedding_and_translation_run_in_parallel(env: RetrievalEnv) -> None:
    embedder = CountingSlowEmbeddingProvider(delay=0.2)
    llm = CountingSlowLLMProvider(delay=0.2)
    retriever = env.make_retriever(embedder=embedder, llm=llm)

    started = time.perf_counter()
    result = await retriever.search(
        env.workspace_id,
        EN_QUANTUM_QUERY,
        SearchOptions(rerank=False),
    )
    elapsed = time.perf_counter() - started

    assert elapsed < 0.35
    assert len(embedder.calls) == 1
    assert llm.calls == [(EN_QUANTUM_QUERY, ["fr"])]
    assert result.debug.query_language == "en"
    assert result.debug.target_languages == ["en", "fr"]
    assert result.debug.translations == {"fr": f"[fr] {EN_QUANTUM_QUERY}"}
    assert result.debug.warnings == []
    assert result.hits
    assert result.hits[0].document_id == env.en_document_id
    assert "Quantum computing" in result.hits[0].content


async def test_query_caches_avoid_repeated_embedding_and_translation(
    env: RetrievalEnv,
) -> None:
    embedder = CountingSlowEmbeddingProvider()
    llm = CountingSlowLLMProvider()
    retriever = env.make_retriever(embedder=embedder, llm=llm)

    first = await retriever.search(
        env.workspace_id,
        EN_GASTRONOMIE_QUERY,
        SearchOptions(rerank=False),
    )
    second = await retriever.search(
        env.workspace_id,
        f"  {EN_GASTRONOMIE_QUERY}  ",
        SearchOptions(rerank=False),
    )

    assert len(embedder.calls) == 1
    assert len(llm.calls) == 1
    assert [hit.model_dump() for hit in second.hits] == [
        hit.model_dump() for hit in first.hits
    ]

    await retriever.search(
        env.workspace_id,
        FR_PLANT_QUERY,
        SearchOptions(rerank=False),
    )

    assert len(embedder.calls) == 2
    assert len(llm.calls) == 2


async def test_translation_failure_is_not_cached(env: RetrievalEnv) -> None:
    llm = FailOnceLLMProvider()
    retriever = env.make_retriever(llm=llm)

    first = await retriever.search(
        env.workspace_id,
        EN_QUANTUM_QUERY,
        SearchOptions(rerank=False),
    )

    assert llm.calls == 1
    assert first.debug.translations == {}
    assert any(
        warning.startswith("translation failed:") for warning in first.debug.warnings
    )
    assert first.hits

    llm.should_fail = False
    second = await retriever.search(
        env.workspace_id,
        EN_QUANTUM_QUERY,
        SearchOptions(rerank=False),
    )

    assert llm.calls == 2
    assert second.debug.translations == {"fr": f"[fr] {EN_QUANTUM_QUERY}"}
    assert not any(
        warning.startswith("translation failed:") for warning in second.debug.warnings
    )
