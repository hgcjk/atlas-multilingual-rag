"""Offline tests for the persistent embedding cache."""

import hashlib
from collections.abc import Callable

import pytest
from sqlalchemy import Engine, create_engine, event, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.config import Settings
from app.db import session as db_session
from app.db.base import Base
from app.models.tables import EmbeddingCacheEntry
from app.providers import factory
from app.providers.base import EmbeddingProvider, EmbeddingResult
from app.providers.cached import CachedEmbeddingProvider
from app.providers.cloud import OpenAICompatibleEmbedding
from app.providers.mock import MockEmbeddingProvider


class RecordingEmbeddingProvider(EmbeddingProvider):
    """Deterministic inner provider that records every batch it receives."""

    def __init__(
        self,
        dimension: int = 4,
        with_sparse: bool = False,
        on_embed: Callable[[list[str]], None] | None = None,
    ) -> None:
        self._dim = dimension
        self._with_sparse = with_sparse
        self._on_embed = on_embed
        self.fail = False
        self.calls: list[list[str]] = []
        self.query_calls: list[list[str]] = []

    @property
    def dimension(self) -> int:
        return self._dim

    @property
    def supports_sparse(self) -> bool:
        return self._with_sparse

    def vector(self, text: str) -> list[float]:
        """Return a deterministic vector that identifies the input text."""
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        chunks = [digest[i : i + 4] for i in range(0, len(digest), 4)]
        return [
            float(int.from_bytes(chunks[i % len(chunks)], "big")) + i
            for i in range(self._dim)
        ]

    def result_for(self, text: str) -> EmbeddingResult:
        sparse = {1: 0.5} if self._with_sparse else None
        return EmbeddingResult(dense=self.vector(text), sparse=sparse)

    async def embed(self, texts: list[str]) -> list[EmbeddingResult]:
        self.calls.append(list(texts))
        if self._on_embed is not None:
            self._on_embed(list(texts))
        if self.fail:
            raise RuntimeError("inner embedding failed")
        return [self.result_for(text) for text in texts]

    async def embed_query(self, texts: list[str]) -> list[EmbeddingResult]:
        self.query_calls.append(list(texts))
        return [self.result_for(text) for text in texts]


def make_session_factory() -> tuple[Engine, sessionmaker]:
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    return engine, sessionmaker(bind=engine, expire_on_commit=False)


def cache_rows(session_factory: sessionmaker) -> list[EmbeddingCacheEntry]:
    with session_factory() as session:
        return list(session.scalars(select(EmbeddingCacheEntry)))


async def test_first_embed_dedupes_and_second_embed_serves_from_cache():
    _, session_factory = make_session_factory()
    inner = RecordingEmbeddingProvider(dimension=4)
    provider = CachedEmbeddingProvider(inner, session_factory, model_key="m1")

    texts = ["alpha", "beta", "alpha"]
    first = await provider.embed(texts)
    assert inner.calls == [["alpha", "beta"]]
    assert [r.dense for r in first] == [inner.vector(text) for text in texts]
    assert all(r.sparse is None for r in first)
    assert provider.misses == 3 and provider.hits == 0
    assert len(cache_rows(session_factory)) == 2

    second = await provider.embed(texts)
    assert inner.calls == [["alpha", "beta"]]
    assert [r.dense for r in second] == [r.dense for r in first]
    assert all(r.sparse is None for r in second)
    assert provider.hits == 3 and provider.misses == 3


async def test_partial_hit_only_sends_new_texts_to_inner():
    _, session_factory = make_session_factory()
    seeding_inner = RecordingEmbeddingProvider(dimension=4)
    await CachedEmbeddingProvider(seeding_inner, session_factory, "m1").embed(["cached"])
    assert seeding_inner.calls == [["cached"]]

    inner = RecordingEmbeddingProvider(dimension=4)
    provider = CachedEmbeddingProvider(inner, session_factory, "m1")
    texts = ["new", "cached", "newer"]
    out = await provider.embed(texts)
    assert inner.calls == [["new", "newer"]]
    assert [r.dense for r in out] == [inner.vector(text) for text in texts]
    assert provider.hits == 1 and provider.misses == 2


async def test_model_key_and_dimension_isolate_cache_entries():
    _, session_factory = make_session_factory()
    inner_a = RecordingEmbeddingProvider(dimension=4)
    provider_a = CachedEmbeddingProvider(inner_a, session_factory, "model-a")
    await provider_a.embed(["same text"])

    inner_b = RecordingEmbeddingProvider(dimension=4)
    provider_b = CachedEmbeddingProvider(inner_b, session_factory, "model-b")
    out_b = await provider_b.embed(["same text"])
    assert inner_b.calls == [["same text"]]
    assert out_b[0].dense == inner_b.vector("same text")

    inner_c = RecordingEmbeddingProvider(dimension=8)
    provider_c = CachedEmbeddingProvider(inner_c, session_factory, "model-a")
    out_c = await provider_c.embed(["same text"])
    assert inner_c.calls == [["same text"]]
    assert len(out_c[0].dense) == 8

    inner_a2 = RecordingEmbeddingProvider(dimension=4)
    provider_a2 = CachedEmbeddingProvider(inner_a2, session_factory, "model-a")
    out_a2 = await provider_a2.embed(["same text"])
    assert inner_a2.calls == []
    assert out_a2[0].dense == inner_a.vector("same text")
    assert len(cache_rows(session_factory)) == 3


async def test_embed_query_bypasses_cache_reads_and_writes():
    _, session_factory = make_session_factory()
    inner = RecordingEmbeddingProvider(dimension=4)
    provider = CachedEmbeddingProvider(inner, session_factory, "m1")
    await provider.embed(["doc text"])
    assert len(cache_rows(session_factory)) == 1
    assert (provider.hits, provider.misses) == (0, 1)

    texts = ["doc text", "question"]
    out = await provider.embed_query(texts)
    assert inner.query_calls == [texts]
    assert inner.calls == [["doc text"]]
    assert [r.dense for r in out] == [inner.vector(text) for text in texts]
    assert len(cache_rows(session_factory)) == 1
    assert (provider.hits, provider.misses) == (0, 1)


async def test_sparse_results_are_returned_but_not_cached():
    _, session_factory = make_session_factory()
    inner = RecordingEmbeddingProvider(dimension=4, with_sparse=True)
    provider = CachedEmbeddingProvider(inner, session_factory, "m1")
    assert provider.supports_sparse is True

    first = await provider.embed(["with sparse"])
    assert first[0].sparse == {1: 0.5}
    assert cache_rows(session_factory) == []

    second = await provider.embed(["with sparse"])
    assert second[0].sparse == {1: 0.5}
    assert inner.calls == [["with sparse"], ["with sparse"]]


async def test_large_batch_lookups_are_split_into_batches_of_1000():
    engine, session_factory = make_session_factory()
    inner = RecordingEmbeddingProvider(dimension=4)
    provider = CachedEmbeddingProvider(inner, session_factory, "m1")
    texts = [f"document {i}" for i in range(2500)]
    first = await provider.embed(texts)
    assert inner.calls == [texts]
    assert [r.dense for r in first] == [inner.vector(text) for text in texts]

    select_statements: list[str] = []

    def record_select(
        conn, cursor, statement, parameters, context, executemany
    ) -> None:
        if "embedding_cache" in statement and statement.lstrip().upper().startswith("SELECT"):
            select_statements.append(statement)

    event.listen(engine, "before_cursor_execute", record_select)
    try:
        second_inner = RecordingEmbeddingProvider(dimension=4)
        second_provider = CachedEmbeddingProvider(second_inner, session_factory, "m1")
        second = await second_provider.embed(texts)
    finally:
        event.remove(engine, "before_cursor_execute", record_select)

    assert second_inner.calls == []
    assert len(select_statements) == 3
    assert [r.dense for r in second] == [r.dense for r in first]
    assert len(cache_rows(session_factory)) == 2500


async def test_concurrent_insert_of_same_key_is_ignored():
    _, session_factory = make_session_factory()
    model_key = "m1"
    text = "race text"
    concurrent_vector = [9.0, 9.0, 9.0, 9.0]

    def insert_elsewhere(_texts: list[str]) -> None:
        with session_factory() as session:
            session.add(
                EmbeddingCacheEntry(
                    model=model_key,
                    dimensions=4,
                    text_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                    vector=list(concurrent_vector),
                )
            )
            session.commit()

    inner = RecordingEmbeddingProvider(dimension=4, on_embed=insert_elsewhere)
    provider = CachedEmbeddingProvider(inner, session_factory, model_key)
    out = await provider.embed([text])
    assert out[0].dense == inner.vector(text)
    rows = cache_rows(session_factory)
    assert len(rows) == 1
    assert rows[0].vector == concurrent_vector


async def test_inner_failure_propagates_and_writes_nothing():
    _, session_factory = make_session_factory()
    seeding_inner = RecordingEmbeddingProvider(dimension=4)
    await CachedEmbeddingProvider(seeding_inner, session_factory, "m1").embed(["cached"])
    assert len(cache_rows(session_factory)) == 1

    inner = RecordingEmbeddingProvider(dimension=4)
    inner.fail = True
    provider = CachedEmbeddingProvider(inner, session_factory, "m1")
    with pytest.raises(RuntimeError, match="inner embedding failed"):
        await provider.embed(["cached", "new text"])
    rows = cache_rows(session_factory)
    assert len(rows) == 1
    assert rows[0].text_hash == hashlib.sha256(b"cached").hexdigest()


def test_factory_cloud_mode_wraps_embedding_with_cache(monkeypatch):
    sentinel_factory = object()
    monkeypatch.setattr(db_session, "get_sessionmaker", lambda: sentinel_factory)
    settings = Settings(
        _env_file=None,
        provider_mode="cloud",
        embedding_api_base="http://example.invalid/v1",
        embedding_api_key="test-key",
        embedding_model="Qwen/Qwen3-Embedding-8B",
        embedding_dim=32,
    )
    embedder = factory.build_embedding(settings)
    assert isinstance(embedder, CachedEmbeddingProvider)
    assert isinstance(embedder.inner, OpenAICompatibleEmbedding)
    assert embedder.model_key == "Qwen/Qwen3-Embedding-8B"
    assert embedder.dimension == 32
    assert embedder.session_factory is sentinel_factory

    mock_embedder = factory.build_embedding(
        Settings(_env_file=None, provider_mode="mock", embedding_dim=8)
    )
    assert isinstance(mock_embedder, MockEmbeddingProvider)
    assert mock_embedder.dimension == 8
