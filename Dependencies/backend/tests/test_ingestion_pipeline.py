"""Offline tests for the ingestion pipeline (SQLite memory + in-memory Qdrant)."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from uuid import UUID, uuid4

import pytest
from qdrant_client import QdrantClient, models
from sqlalchemy import Engine, create_engine, func, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from tokenizers import Tokenizer

from app.core.config import Settings
from app.db.base import Base
from app.ingestion import pipeline
from app.ingestion.parsing import FileTooLargeError, UnsupportedFileTypeError
from app.ingestion.pipeline import IngestionService
from app.models import Chunk, Document, User, Workspace
from app.providers.base import EmbeddingProvider, EmbeddingResult
from app.providers.mock import MockEmbeddingProvider
from app.storage import InMemoryFileStore, LocalFileStore
from app.vectorstore.qdrant_store import DENSE, LEXICAL, SPARSE, ChunkPayload, ensure_collection
from tests.helpers import build_pdf, build_tokenizer

warnings.filterwarnings("ignore", message="Payload indexes have no effect")

PDF_PAGES: list[list[tuple[str, str]]] = [
    [
        ("Le renard brun rapide saute par-dessus le chien paresseux.", "helv"),
        ("Les étudiants préparent leurs examens avec beaucoup de sérieux.", "helv"),
    ],
    [
        ("The quick brown fox jumps over the lazy dog.", "helv"),
        ("Students review their applied linguistics exams with care.", "helv"),
    ],
    [
        ("La bibliothèque municipale conserve des archives anciennes.", "helv"),
        ("Les chercheurs consultent ces documents avec patience.", "helv"),
    ],
]
TEST_TEXTS = [text for page in PDF_PAGES for text, _ in page]


def _mixed_pdf() -> bytes:
    return build_pdf(PDF_PAGES)


@dataclass
class PipelineEnv:
    engine: Engine
    session_factory: sessionmaker
    qdrant: QdrantClient
    settings: Settings
    embedder: MockEmbeddingProvider
    tokenizer: Tokenizer
    file_store: InMemoryFileStore
    owner_id: UUID
    workspace_id: UUID

    def make_service(
        self,
        embedder: EmbeddingProvider | None = None,
        **kwargs: int,
    ) -> IngestionService:
        return IngestionService(
            session_factory=self.session_factory,
            qdrant=self.qdrant,
            embedder=embedder or self.embedder,
            tokenizer=self.tokenizer,
            file_store=self.file_store,
            settings=self.settings,
            **kwargs,
        )


@pytest.fixture
def env() -> PipelineEnv:
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, expire_on_commit=False)
    settings = Settings(embedding_dim=16, qdrant_collection="test")
    qdrant = QdrantClient(":memory:")
    ensure_collection(qdrant, settings)
    embedder = MockEmbeddingProvider(dimension=16)
    tokenizer = build_tokenizer(TEST_TEXTS)
    file_store = InMemoryFileStore()
    with session_factory() as session:
        user = User(email="owner@example.com")
        workspace = Workspace(owner=user, name="main")
        session.add_all([user, workspace])
        session.commit()
        owner_id, workspace_id = user.id, workspace.id
    return PipelineEnv(
        engine=engine,
        session_factory=session_factory,
        qdrant=qdrant,
        settings=settings,
        embedder=embedder,
        tokenizer=tokenizer,
        file_store=file_store,
        owner_id=owner_id,
        workspace_id=workspace_id,
    )


class FlakyEmbedder(EmbeddingProvider):
    """Fails the first embed call, then delegates to the wrapped provider."""

    def __init__(self, inner: EmbeddingProvider) -> None:
        self._inner = inner
        self.calls = 0

    @property
    def dimension(self) -> int:
        return self._inner.dimension

    @property
    def supports_sparse(self) -> bool:
        return self._inner.supports_sparse

    async def embed(self, texts: list[str]) -> list[EmbeddingResult]:
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("embedding failed")
        return await self._inner.embed(texts)


def _get_document(env: PipelineEnv, document_id: UUID) -> Document | None:
    with env.session_factory() as session:
        return session.get(Document, document_id)


def _list_chunks(env: PipelineEnv, document_id: UUID | None = None) -> list[Chunk]:
    with env.session_factory() as session:
        statement = select(Chunk).order_by(Chunk.chunk_index)
        if document_id is not None:
            statement = statement.where(Chunk.document_id == document_id)
        return list(session.scalars(statement).all())


def _document_count(env: PipelineEnv) -> int:
    with env.session_factory() as session:
        return session.scalar(select(func.count(Document.id))) or 0


def _scroll_points(env: PipelineEnv, **filters: str) -> list[models.Record]:
    conditions = [
        models.FieldCondition(key=key, match=models.MatchValue(value=value))
        for key, value in filters.items()
    ]
    points, _ = env.qdrant.scroll(
        collection_name=env.settings.qdrant_collection,
        scroll_filter=models.Filter(must=conditions) if conditions else None,
        limit=1000,
        with_payload=True,
        with_vectors=True,
    )
    return list(points)


async def test_process_indexes_document_and_builds_matching_points(env: PipelineEnv):
    service = env.make_service(
        max_tokens=25,
        overlap_tokens=5,
        embed_batch_size=2,
        upsert_batch_size=2,
    )
    document, created = service.register_upload(
        env.workspace_id, env.owner_id, "mixed.pdf", _mixed_pdf()
    )
    assert created is True
    assert document.id is not None
    assert document.status == "pending"

    await service.process(document.id)

    stored = _get_document(env, document.id)
    assert stored is not None
    assert stored.status == "indexed"
    assert stored.page_count == 3
    assert stored.detected_languages
    assert "fr" in stored.detected_languages
    assert "en" in stored.detected_languages
    assert stored.error is None

    chunks = _list_chunks(env, document.id)
    points = _scroll_points(env, document_id=str(document.id))
    assert chunks
    assert len(chunks) == len(points)
    assert env.qdrant.count(env.settings.qdrant_collection, exact=True).count == len(chunks)
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    for chunk in chunks:
        assert chunk.document_id == document.id
        assert chunk.workspace_id == env.workspace_id
        assert chunk.language
        assert 1 <= chunk.page_number <= 3
        assert chunk.token_count is not None

    expected_payload_keys = set(ChunkPayload.__annotations__)
    assert {str(point.id) for point in points} == {str(chunk.id) for chunk in chunks}
    for point in points:
        assert set(point.payload) == expected_payload_keys
        assert point.payload["chunk_id"] == str(point.id)
        assert point.payload["workspace_id"] == str(env.workspace_id)
        assert point.payload["document_id"] == str(document.id)
        assert point.payload["owner_id"] == str(env.owner_id)
        assert point.payload["language"]
        assert 1 <= point.payload["page_number"] <= 3
        assert DENSE in point.vector
        assert len(point.vector[DENSE]) == 16
        assert LEXICAL in point.vector
        assert SPARSE in point.vector


async def test_point_vectors_omit_empty_lexical_and_missing_sparse(
    env: PipelineEnv, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(pipeline, "lexical_vector", lambda tokenizer, text: ([], []))
    service = env.make_service(embedder=MockEmbeddingProvider(dimension=16, with_sparse=False))
    document, created = service.register_upload(
        env.workspace_id,
        env.owner_id,
        "notes.txt",
        b"Le renard brun rapide saute par-dessus le chien paresseux.",
    )
    assert created is True

    await service.process(document.id)

    points = _scroll_points(env, document_id=str(document.id))
    assert points
    for point in points:
        assert DENSE in point.vector
        assert LEXICAL not in point.vector
        assert SPARSE not in point.vector


async def test_workspace_filter_isolates_points(env: PipelineEnv):
    service = env.make_service(max_tokens=25, overlap_tokens=5)
    with env.session_factory() as session:
        second = Workspace(owner_id=env.owner_id, name="second")
        session.add(second)
        session.commit()
        second_id = second.id

    pdf = _mixed_pdf()
    doc_one, created_one = service.register_upload(
        env.workspace_id, env.owner_id, "same.pdf", pdf
    )
    doc_two, created_two = service.register_upload(second_id, env.owner_id, "same.pdf", pdf)
    assert created_one is True
    assert created_two is True
    assert doc_one.id != doc_two.id

    await service.process(doc_one.id)
    await service.process(doc_two.id)

    points_one = _scroll_points(env, workspace_id=str(env.workspace_id))
    points_two = _scroll_points(env, workspace_id=str(second_id))
    chunks_one = _list_chunks(env, doc_one.id)
    chunks_two = _list_chunks(env, doc_two.id)
    assert points_one and points_two
    assert len(points_one) == len(chunks_one)
    assert len(points_two) == len(chunks_two)
    assert {point.payload["workspace_id"] for point in points_one} == {str(env.workspace_id)}
    assert {point.payload["workspace_id"] for point in points_two} == {str(second_id)}
    assert {point.payload["document_id"] for point in points_one} == {str(doc_one.id)}
    assert {point.payload["document_id"] for point in points_two} == {str(doc_two.id)}
    assert {str(point.id) for point in points_one}.isdisjoint(
        {str(point.id) for point in points_two}
    )


def test_duplicate_upload_returns_existing_document_without_new_file(env: PipelineEnv):
    service = env.make_service()
    pdf = _mixed_pdf()

    first, created_first = service.register_upload(
        env.workspace_id, env.owner_id, "mixed.pdf", pdf
    )
    second, created_second = service.register_upload(
        env.workspace_id, env.owner_id, "mixed.pdf", pdf
    )

    assert created_first is True
    assert created_second is False
    assert second.id == first.id
    assert second.filename == "mixed.pdf"
    assert _document_count(env) == 1
    assert len(env.file_store._data) == 1


async def test_repeated_process_does_not_duplicate_chunks_or_points(env: PipelineEnv):
    service = env.make_service(max_tokens=25, overlap_tokens=5)
    document, _ = service.register_upload(
        env.workspace_id, env.owner_id, "mixed.pdf", _mixed_pdf()
    )

    await service.process(document.id)
    chunks_first = len(_list_chunks(env, document.id))
    points_first = len(_scroll_points(env, document_id=str(document.id)))

    await service.process(document.id)
    chunks_second = len(_list_chunks(env, document.id))
    points_second = len(_scroll_points(env, document_id=str(document.id)))

    assert chunks_first > 0
    assert chunks_second == chunks_first
    assert points_second == points_first
    assert env.qdrant.count(env.settings.qdrant_collection, exact=True).count == chunks_second
    stored = _get_document(env, document.id)
    assert stored is not None
    assert stored.status == "indexed"


async def test_corrupt_pdf_marks_failed_without_points(env: PipelineEnv):
    service = env.make_service()
    document, created = service.register_upload(
        env.workspace_id, env.owner_id, "broken.pdf", b"%PDF-1.4 not a valid pdf"
    )
    assert created is True

    await service.process(document.id)

    stored = _get_document(env, document.id)
    assert stored is not None
    assert stored.status == "failed"
    assert stored.error is not None
    assert stored.error.startswith("ParsingError")
    assert len(stored.error) <= 1000
    assert _list_chunks(env, document.id) == []
    assert _scroll_points(env, document_id=str(document.id)) == []


async def test_embedding_failure_then_retry_succeeds(env: PipelineEnv):
    flaky = FlakyEmbedder(MockEmbeddingProvider(dimension=16))
    service = env.make_service(embedder=flaky, max_tokens=25, overlap_tokens=5)
    document, _ = service.register_upload(
        env.workspace_id, env.owner_id, "mixed.pdf", _mixed_pdf()
    )

    await service.process(document.id)

    failed = _get_document(env, document.id)
    assert failed is not None
    assert failed.status == "failed"
    assert failed.error == "RuntimeError: embedding failed"
    assert _list_chunks(env, document.id) == []
    assert _scroll_points(env, document_id=str(document.id)) == []

    assert await service.retry(document.id) is True
    indexed = _get_document(env, document.id)
    assert indexed is not None
    assert indexed.status == "indexed"
    assert indexed.error is None
    chunks = _list_chunks(env, document.id)
    assert chunks
    assert len(_scroll_points(env, document_id=str(document.id))) == len(chunks)
    assert await service.retry(document.id) is False


async def test_retry_requires_failed_status(env: PipelineEnv):
    service = env.make_service()
    document, _ = service.register_upload(
        env.workspace_id,
        env.owner_id,
        "notes.txt",
        b"Le renard brun rapide saute par-dessus le chien paresseux.",
    )
    assert await service.retry(document.id) is False
    assert await service.retry(uuid4()) is False


async def test_delete_removes_document_chunks_points_and_file(env: PipelineEnv):
    service = env.make_service(max_tokens=25, overlap_tokens=5)
    document, _ = service.register_upload(
        env.workspace_id, env.owner_id, "mixed.pdf", _mixed_pdf()
    )
    await service.process(document.id)
    assert _list_chunks(env, document.id)
    assert _scroll_points(env, document_id=str(document.id))
    assert env.file_store._data

    assert service.delete(document.id) is True

    assert _get_document(env, document.id) is None
    assert _list_chunks(env, document.id) == []
    assert _scroll_points(env, document_id=str(document.id)) == []
    assert env.qdrant.count(env.settings.qdrant_collection, exact=True).count == 0
    assert env.file_store._data == {}
    assert service.delete(document.id) is False
    assert service.delete(uuid4()) is False


def test_register_upload_rejects_unsupported_extension_and_oversized_file(
    env: PipelineEnv, monkeypatch: pytest.MonkeyPatch
):
    service = env.make_service()

    with pytest.raises(UnsupportedFileTypeError):
        service.register_upload(env.workspace_id, env.owner_id, "notes.docx", b"data")
    assert _document_count(env) == 0
    assert env.file_store._data == {}

    monkeypatch.setattr(pipeline, "MAX_FILE_BYTES", 8)
    with pytest.raises(FileTooLargeError):
        service.register_upload(env.workspace_id, env.owner_id, "notes.txt", b"x" * 9)
    assert _document_count(env) == 0
    assert env.file_store._data == {}


def test_local_file_store_rejects_traversal_keys_without_writing_disk():
    store = LocalFileStore("__atlas_storage_key_test__")
    with pytest.raises(ValueError):
        store.save("../x", b"data")
    with pytest.raises(ValueError):
        store.save("..", b"data")
    with pytest.raises(ValueError):
        store.save("nested/file.txt", b"data")
    with pytest.raises(ValueError):
        store.load("../x")
    with pytest.raises(ValueError):
        store.delete("../x")
    assert not store.root.exists()


async def test_process_missing_document_logs_and_returns(env: PipelineEnv, caplog):
    service = env.make_service()
    with caplog.at_level("WARNING"):
        await service.process(uuid4())
    assert any("not found" in record.getMessage() for record in caplog.records)
