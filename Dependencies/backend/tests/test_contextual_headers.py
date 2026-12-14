"""Offline tests for contextual chunk headers (ingestion, caching, retrieval, script)."""

from __future__ import annotations

import hashlib
import math
import warnings
from dataclasses import dataclass
from uuid import UUID

import pytest
from qdrant_client import QdrantClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from tokenizers import Tokenizer

from app.core.config import Settings
from app.db.base import Base
from app.ingestion.headers import build_context_header, with_header
from app.ingestion.lexical import lexical_vector
from app.ingestion.pipeline import IngestionService
from app.models import Chunk, Document, EmbeddingCacheEntry, User, Workspace
from app.providers.base import EmbeddingProvider, EmbeddingResult, RerankResult
from app.providers.cached import CachedEmbeddingProvider
from app.providers.mock import MockEmbeddingProvider, MockLLMProvider, MockRerankerProvider
from app.retrieval.models import SearchOptions
from app.retrieval.retriever import Retriever
from app.storage import InMemoryFileStore
from app.vectorstore.qdrant_store import DENSE, LEXICAL, ensure_collection
from scripts.ingest_corpus import ingest_files, parse_args, parse_sources_table
from tests.helpers import build_tokenizer

warnings.filterwarnings("ignore", message="Payload indexes have no effect")

PAGE_TEXT = "The quick brown fox jumps over the lazy dog."
TITLE = "UNESCO Ethics Recommendation"
HEADER = "[Document: UNESCO Ethics Recommendation]"
FILENAME = "en/unesco_recommendation_2021.txt"
QUERY = "why does the quick brown fox jump over the lazy dog"

TOKENIZER_TEXTS = [
    PAGE_TEXT,
    PAGE_TEXT.lower(),
    HEADER,
    HEADER.lower(),
    TITLE,
    TITLE.lower(),
    FILENAME,
    QUERY,
    QUERY.lower(),
]


class SpyEmbeddingProvider(MockEmbeddingProvider):
    """Mock embedder that records every batch of texts passed to embed()."""

    def __init__(self, dimension: int = 16) -> None:
        super().__init__(dimension=dimension)
        self.calls: list[list[str]] = []

    async def embed(self, texts: list[str]) -> list[EmbeddingResult]:
        self.calls.append(list(texts))
        return await super().embed(texts)


class DeterministicEmbeddingProvider(EmbeddingProvider):
    """Dense-only deterministic embedder that records its input batches."""

    def __init__(self, dimension: int = 8) -> None:
        self._dim = dimension
        self.calls: list[list[str]] = []

    @property
    def dimension(self) -> int:
        return self._dim

    @property
    def supports_sparse(self) -> bool:
        return False

    def vector(self, text: str) -> list[float]:
        """Return a text-specific dense vector."""
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [float(digest[index % len(digest)]) + index for index in range(self._dim)]

    async def embed(self, texts: list[str]) -> list[EmbeddingResult]:
        self.calls.append(list(texts))
        return [EmbeddingResult(dense=self.vector(text)) for text in texts]

    async def embed_query(self, texts: list[str]) -> list[EmbeddingResult]:
        return [EmbeddingResult(dense=self.vector(text)) for text in texts]


class SpyRerankerProvider(MockRerankerProvider):
    """Mock reranker that records the candidate texts it receives."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str]]] = []

    async def rerank(
        self, query: str, documents: list[str], top_n: int | None = None
    ) -> list[RerankResult]:
        self.calls.append((query, list(documents)))
        return await super().rerank(query, documents, top_n)


@dataclass
class ContextEnv:
    session_factory: sessionmaker
    qdrant: QdrantClient
    settings: Settings
    tokenizer: Tokenizer
    file_store: InMemoryFileStore
    owner_id: UUID
    workspace_id: UUID

    def make_service(
        self,
        *,
        embedder: EmbeddingProvider | None = None,
        contextual_headers: bool = False,
        **kwargs: int,
    ) -> IngestionService:
        return IngestionService(
            session_factory=self.session_factory,
            qdrant=self.qdrant,
            embedder=embedder or MockEmbeddingProvider(dimension=16),
            tokenizer=self.tokenizer,
            file_store=self.file_store,
            settings=self.settings,
            contextual_headers=contextual_headers,
            **kwargs,
        )


def _make_env() -> ContextEnv:
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, expire_on_commit=False)
    settings = Settings(embedding_dim=16, qdrant_collection="contextual_headers_test")
    qdrant = QdrantClient(":memory:")
    ensure_collection(qdrant, settings)
    with session_factory() as session:
        user = User(email="ctx-owner@example.com")
        workspace = Workspace(owner=user, name="atlas-corpus-ctx")
        session.add_all([user, workspace])
        session.commit()
        owner_id, workspace_id = user.id, workspace.id
    return ContextEnv(
        session_factory=session_factory,
        qdrant=qdrant,
        settings=settings,
        tokenizer=build_tokenizer(TOKENIZER_TEXTS),
        file_store=InMemoryFileStore(),
        owner_id=owner_id,
        workspace_id=workspace_id,
    )


def _chunks(env: ContextEnv, document_id: UUID) -> list[Chunk]:
    with env.session_factory() as session:
        statement = (
            select(Chunk).where(Chunk.document_id == document_id).order_by(Chunk.chunk_index)
        )
        return list(session.scalars(statement).all())


def _points(env: ContextEnv, document_id: UUID) -> list:
    points, _ = env.qdrant.scroll(
        collection_name=env.settings.qdrant_collection,
        limit=100,
        with_payload=True,
        with_vectors=True,
    )
    return [point for point in points if point.payload["document_id"] == str(document_id)]


def _normalised(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


def test_build_context_header_uses_title_when_present() -> None:
    assert build_context_header("  Paris Agreement  ", "en/ignored.pdf", "en") == (
        "[Document: Paris Agreement]"
    )


def test_build_context_header_falls_back_to_cleaned_filename() -> None:
    assert build_context_header(None, "en/paris_agreement_2015.pdf", "en") == (
        "[Document: paris agreement 2015]"
    )
    assert build_context_header("   ", "dir\\my_notes.txt", "fr") == "[Document: my notes]"


def test_build_context_header_truncates_overlong_titles() -> None:
    header = build_context_header("A" * 300, "doc.pdf", "en")
    assert header.startswith("[Document: A")
    assert header.endswith("…")
    assert len(header) <= 200
    assert len(header) == 200


def test_with_header_handles_missing_and_present_headers() -> None:
    assert with_header(None, "content") == "content"
    assert with_header("", "content") == "content"
    assert with_header("[Document: X]", "content") == "[Document: X]\ncontent"


async def test_pipeline_with_contextual_headers_embeds_header_text_and_keeps_content() -> None:
    env = _make_env()
    spy = SpyEmbeddingProvider(dimension=16)
    service = env.make_service(embedder=spy, contextual_headers=True)
    document, created = service.register_upload(
        env.workspace_id, env.owner_id, FILENAME, PAGE_TEXT.encode("utf-8"), title=TITLE
    )
    assert created is True
    assert document.title == TITLE

    await service.process(document.id)

    chunks = _chunks(env, document.id)
    assert len(chunks) == 1
    chunk = chunks[0]
    expected_header = build_context_header(TITLE, FILENAME, chunk.language)
    assert expected_header == HEADER
    assert chunk.context_header == expected_header
    assert chunk.content == PAGE_TEXT
    assert not chunk.content.startswith("[Document:")
    assert spy.calls == [[with_header(expected_header, PAGE_TEXT)]]

    points = _points(env, document.id)
    assert len(points) == 1
    point = points[0]
    lexical = point.vector[LEXICAL]
    indices = lexical.indices if hasattr(lexical, "indices") else lexical["indices"]
    lexical_indices = set(indices)
    header_ids = set(env.tokenizer.encode(expected_header.lower(), add_special_tokens=False).ids)
    original_ids = set(lexical_vector(env.tokenizer, PAGE_TEXT)[0])
    header_only_ids = header_ids - original_ids
    assert header_only_ids
    assert header_only_ids <= lexical_indices
    assert sorted(lexical_indices) == lexical_vector(
        env.tokenizer, with_header(expected_header, PAGE_TEXT)
    )[0]


async def test_pipeline_without_contextual_headers_embeds_original_content() -> None:
    env = _make_env()
    spy = SpyEmbeddingProvider(dimension=16)
    service = env.make_service(embedder=spy, contextual_headers=False)
    document, created = service.register_upload(
        env.workspace_id, env.owner_id, FILENAME, PAGE_TEXT.encode("utf-8"), title=TITLE
    )
    assert created is True

    await service.process(document.id)

    chunks = _chunks(env, document.id)
    assert len(chunks) == 1
    assert chunks[0].context_header is None
    assert chunks[0].content == PAGE_TEXT
    assert spy.calls == [[PAGE_TEXT]]


async def test_register_upload_fills_missing_title_on_existing_document() -> None:
    env = _make_env()
    service = env.make_service()
    data = b"Alpha beta gamma delta."

    first, created_first = service.register_upload(
        env.workspace_id, env.owner_id, "notes.txt", data
    )
    assert created_first is True
    assert first.title is None

    second, created_second = service.register_upload(
        env.workspace_id, env.owner_id, "notes.txt", data, title="  Filled Title  "
    )
    assert created_second is False
    assert second.id == first.id
    assert second.title == "Filled Title"

    third, created_third = service.register_upload(
        env.workspace_id, env.owner_id, "notes.txt", data, title="Replacement Title"
    )
    assert created_third is False
    assert third.title == "Filled Title"
    with env.session_factory() as session:
        stored = session.get(Document, first.id)
        assert stored is not None
        assert stored.title == "Filled Title"


async def test_embedding_cache_does_not_reuse_original_content_vector_for_header_text() -> None:
    env = _make_env()
    inner = DeterministicEmbeddingProvider(dimension=16)
    provider = CachedEmbeddingProvider(inner, env.session_factory, model_key="test-model")
    seeded = await provider.embed([PAGE_TEXT])
    assert inner.calls == [[PAGE_TEXT]]
    original_vector = seeded[0].dense

    service = env.make_service(embedder=provider, contextual_headers=True)
    document, _ = service.register_upload(
        env.workspace_id, env.owner_id, FILENAME, PAGE_TEXT.encode("utf-8"), title=TITLE
    )
    await service.process(document.id)

    header_text = with_header(HEADER, PAGE_TEXT)
    assert header_text != PAGE_TEXT
    assert inner.calls == [[PAGE_TEXT], [header_text]]
    assert (provider.hits, provider.misses) == (0, 2)
    with env.session_factory() as session:
        rows = list(session.scalars(select(EmbeddingCacheEntry)).all())
    hashes = {row.text_hash for row in rows}
    assert hashlib.sha256(PAGE_TEXT.encode("utf-8")).hexdigest() in hashes
    assert hashlib.sha256(header_text.encode("utf-8")).hexdigest() in hashes
    assert len(rows) == 2

    points = _points(env, document.id)
    assert len(points) == 1
    dense = points[0].vector[DENSE]
    assert dense == pytest.approx(_normalised(inner.vector(header_text)))
    assert dense != pytest.approx(_normalised(original_vector))


async def test_retriever_passes_header_text_to_reranker_but_returns_original_content() -> None:
    env = _make_env()
    service = env.make_service(contextual_headers=True)
    document, _ = service.register_upload(
        env.workspace_id, env.owner_id, FILENAME, PAGE_TEXT.encode("utf-8"), title=TITLE
    )
    await service.process(document.id)
    chunks = _chunks(env, document.id)
    assert len(chunks) == 1
    chunk = chunks[0]
    expected_header = chunk.context_header
    assert expected_header == HEADER

    reranker = SpyRerankerProvider()
    retriever = Retriever(
        session_factory=env.session_factory,
        qdrant=env.qdrant,
        embedder=MockEmbeddingProvider(dimension=16),
        llm=MockLLMProvider(),
        reranker=reranker,
        tokenizer=env.tokenizer,
        settings=env.settings,
    )
    result = await retriever.search(
        env.workspace_id,
        QUERY,
        SearchOptions(top_k=5, rerank=True, translate_query=False),
    )

    assert result.hits
    assert len(reranker.calls) == 1
    _, rerank_documents = reranker.calls[0]
    assert rerank_documents == [with_header(expected_header, chunk.content)]
    assert all(doc_text.startswith(f"{expected_header}\n") for doc_text in rerank_documents)
    for hit in result.hits:
        assert hit.chunk_id == chunk.id
        assert hit.content == chunk.content
        assert not hit.content.startswith("[Document:")


def test_parse_sources_table_strips_markdown_asterisks_from_document_title() -> None:
    table = (
        "| File | Lang | Group | Document |\n"
        "|---|---|---|---|\n"
        "| en/a.pdf | en | g | UNESCO, *Recommendation on Ethics* (2022) |\n"
    )
    parsed = parse_sources_table(table)
    assert parsed["en/a.pdf"]["Document"] == "UNESCO, Recommendation on Ethics (2022)"
    assert "*" not in parsed["en/a.pdf"]["Document"]


def test_parse_args_contextual_headers_flag() -> None:
    assert parse_args([]).contextual_headers is None  # None = use the CONTEXTUAL_HEADERS setting
    assert parse_args(["--contextual-headers"]).contextual_headers is True
    assert parse_args(["--no-contextual-headers"]).contextual_headers is False


async def test_ingest_files_passes_cleaned_title_and_writes_context_headers() -> None:
    env = _make_env()
    service = env.make_service(contextual_headers=True)
    sources = {
        "en/a.txt": {
            "File": "en/a.txt",
            "Lang": "en",
            "Group": "g",
            "Document": "UNESCO, *Recommendation on Ethics* (2022)",
        }
    }
    summary = await ingest_files(
        service,
        env.session_factory,
        env.workspace_id,
        env.owner_id,
        [("en/a.txt", PAGE_TEXT.encode("utf-8"))],
        concurrency=1,
        sources=sources,
    )
    assert summary.ingested == 1
    assert summary.failed == 0

    with env.session_factory() as session:
        document = session.scalars(select(Document)).one()
        assert document.title == "UNESCO, Recommendation on Ethics (2022)"
        chunks = list(
            session.scalars(
                select(Chunk).where(Chunk.document_id == document.id).order_by(Chunk.chunk_index)
            ).all()
        )
    assert chunks
    expected_header = "[Document: UNESCO, Recommendation on Ethics (2022)]"
    assert all(chunk.context_header == expected_header for chunk in chunks)
    assert all(chunk.content == PAGE_TEXT for chunk in chunks)
