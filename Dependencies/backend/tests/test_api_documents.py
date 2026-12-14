"""Offline API tests for workspaces and documents."""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from sqlalchemy import Engine, create_engine, func, select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.api import deps
from app.core.config import Settings
from app.db.base import Base
from app.ingestion import pipeline
from app.ingestion.pipeline import IngestionService
from app.main import create_app
from app.models import Chunk, Document, User, Workspace
from app.providers.mock import MockEmbeddingProvider
from app.storage import InMemoryFileStore
from app.vectorstore.qdrant_store import ensure_collection
from tests.helpers import build_pdf, build_tokenizer

warnings.filterwarnings("ignore", message="Payload indexes have no effect")

PDF_PAGES: list[list[tuple[str, str]]] = [
    [
        ("Le renard brun rapide saute par-dessus le chien paresseux.", "helv"),
        ("The quick brown fox jumps over the lazy dog.", "helv"),
    ],
    [
        ("Les étudiants préparent leurs examens avec beaucoup de sérieux.", "helv"),
        ("Students review their applied linguistics exams with care.", "helv"),
    ],
]
TEST_TEXTS = [text for page in PDF_PAGES for text, _ in page]


@dataclass
class ApiEnv:
    client: TestClient
    engine: Engine
    session_factory: sessionmaker
    service: IngestionService
    qdrant: QdrantClient
    file_store: InMemoryFileStore
    user_id: UUID

    def create_workspace(self, name: str = "Docs") -> dict:
        response = self.client.post("/api/workspaces", json={"name": name})
        assert response.status_code == 201
        return response.json()

    def upload(self, workspace_id: UUID | str, filename: str, data: bytes):
        return self.client.post(
            f"/api/workspaces/{workspace_id}/documents",
            files={"file": (filename, data, "application/octet-stream")},
        )


@pytest.fixture
def env() -> Iterator[ApiEnv]:
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, expire_on_commit=False)
    settings = Settings(embedding_dim=16, qdrant_collection="api_test")
    qdrant = QdrantClient(":memory:")
    ensure_collection(qdrant, settings)
    tokenizer = build_tokenizer(TEST_TEXTS)
    file_store = InMemoryFileStore()
    service = IngestionService(
        session_factory=session_factory,
        qdrant=qdrant,
        embedder=MockEmbeddingProvider(dimension=16),
        tokenizer=tokenizer,
        file_store=file_store,
        settings=settings,
        max_tokens=25,
        overlap_tokens=5,
    )
    with session_factory() as session:
        user = User(email="dev@local")
        session.add(user)
        session.commit()
        user_id = user.id

    app = create_app()

    def override_get_session() -> Iterator[Session]:
        session = session_factory()
        try:
            yield session
        finally:
            session.close()

    def override_get_current_user() -> User:
        with session_factory() as session:
            current = session.get(User, user_id)
            assert current is not None
            session.expunge(current)
            return current

    app.dependency_overrides[deps.get_session] = override_get_session
    app.dependency_overrides[deps.get_current_user] = override_get_current_user
    app.dependency_overrides[deps.get_ingestion_service] = lambda: service

    client = TestClient(app)
    yield ApiEnv(
        client=client,
        engine=engine,
        session_factory=session_factory,
        service=service,
        qdrant=qdrant,
        file_store=file_store,
        user_id=user_id,
    )
    app.dependency_overrides.clear()


def test_create_and_list_workspaces(env: ApiEnv):
    first = env.client.post("/api/workspaces", json={"name": "  Research  "})
    assert first.status_code == 201
    first_body = first.json()
    assert first_body["name"] == "Research"
    assert first_body["document_count"] == 0
    assert UUID(first_body["id"])

    second = env.client.post("/api/workspaces", json={"name": "Teaching"})
    assert second.status_code == 201
    assert second.json()["name"] == "Teaching"

    # Give the two rows distinct timestamps so ordering is deterministic on SQLite.
    with env.session_factory() as session:
        workspace_one = session.get(Workspace, UUID(first_body["id"]))
        workspace_two = session.get(Workspace, UUID(second.json()["id"]))
        assert workspace_one is not None and workspace_two is not None
        workspace_one.created_at = datetime(2024, 1, 1)
        workspace_two.created_at = datetime(2024, 1, 2)
        session.commit()

    response = env.client.get("/api/workspaces")
    assert response.status_code == 200
    items = response.json()
    assert [item["name"] for item in items] == ["Research", "Teaching"]
    assert items[0]["created_at"] < items[1]["created_at"]


def test_workspace_name_validation(env: ApiEnv):
    assert env.client.post("/api/workspaces", json={"name": "   "}).status_code == 422
    assert env.client.post("/api/workspaces", json={"name": "x" * 201}).status_code == 422


def test_upload_pdf_is_indexed_and_listed(env: ApiEnv):
    workspace = env.create_workspace()
    response = env.upload(workspace["id"], "mixed.pdf", build_pdf(PDF_PAGES))
    assert response.status_code == 201
    upload = response.json()
    assert upload["created"] is True
    assert upload["document"]["status"] == "pending"
    assert upload["document"]["workspace_id"] == workspace["id"]
    document_id = upload["document"]["id"]

    detail = env.client.get(f"/api/documents/{document_id}")
    assert detail.status_code == 200
    document = detail.json()
    assert document["status"] == "indexed"
    assert document["chunk_count"] > 0
    assert document["page_count"] == len(PDF_PAGES)
    assert document["error"] is None
    assert document["detected_languages"]

    with env.session_factory() as session:
        expected_chunks = session.scalar(
            select(func.count(Chunk.id)).where(Chunk.document_id == UUID(document_id))
        )
    assert document["chunk_count"] == expected_chunks

    listing = env.client.get(f"/api/workspaces/{workspace['id']}/documents")
    assert listing.status_code == 200
    documents = listing.json()
    assert [item["id"] for item in documents] == [document_id]
    assert documents[0]["chunk_count"] == document["chunk_count"]

    workspaces = env.client.get("/api/workspaces").json()
    assert workspaces[0]["document_count"] == 1


def test_duplicate_upload_returns_existing_without_rescheduling(
    env: ApiEnv, monkeypatch: pytest.MonkeyPatch
):
    workspace = env.create_workspace()
    calls: list[UUID] = []
    original_process = env.service.process

    async def spy_process(document_id: UUID) -> None:
        calls.append(document_id)
        await original_process(document_id)

    monkeypatch.setattr(env.service, "process", spy_process)

    pdf = build_pdf(PDF_PAGES)
    first = env.upload(workspace["id"], "mixed.pdf", pdf)
    assert first.status_code == 201
    assert first.json()["created"] is True
    assert len(calls) == 1

    second = env.upload(workspace["id"], "mixed.pdf", pdf)
    assert second.status_code == 200
    body = second.json()
    assert body["created"] is False
    assert body["document"]["id"] == first.json()["document"]["id"]
    assert body["document"]["status"] == "indexed"
    assert len(calls) == 1

    with env.session_factory() as session:
        document_count = session.scalar(select(func.count(Document.id)))
        chunk_count = session.scalar(select(func.count(Chunk.id)))
    assert document_count == 1
    assert chunk_count == body["document"]["chunk_count"]


def test_upload_unsupported_extension_returns_415(env: ApiEnv):
    workspace = env.create_workspace()
    response = env.upload(workspace["id"], "notes.docx", b"not supported")
    assert response.status_code == 415
    assert env.client.get(f"/api/workspaces/{workspace['id']}/documents").json() == []


def test_upload_too_large_returns_413(env: ApiEnv, monkeypatch: pytest.MonkeyPatch):
    workspace = env.create_workspace()
    monkeypatch.setattr(pipeline, "MAX_FILE_BYTES", 8)
    response = env.upload(workspace["id"], "notes.txt", b"x" * 9)
    assert response.status_code == 413
    assert env.client.get(f"/api/workspaces/{workspace['id']}/documents").json() == []


def test_unknown_or_foreign_workspace_returns_404(env: ApiEnv):
    with env.session_factory() as session:
        other = User(email="other@example.com")
        foreign_workspace = Workspace(owner=other, name="Foreign")
        session.add_all([other, foreign_workspace])
        session.commit()
        foreign_workspace_id = foreign_workspace.id

    missing_id = uuid4()
    for workspace_id in (foreign_workspace_id, missing_id):
        upload = env.upload(workspace_id, "notes.txt", b"hello world")
        assert upload.status_code == 404
        listing = env.client.get(f"/api/workspaces/{workspace_id}/documents")
        assert listing.status_code == 404


def test_foreign_or_missing_document_returns_404(env: ApiEnv):
    with env.session_factory() as session:
        other = User(email="other@example.com")
        foreign_workspace = Workspace(owner=other, name="Foreign")
        foreign_document = Document(
            owner=other,
            workspace=foreign_workspace,
            filename="secret.txt",
            file_hash="a" * 64,
            status="indexed",
        )
        session.add_all([other, foreign_workspace, foreign_document])
        session.commit()
        foreign_document_id = foreign_document.id

    for document_id in (foreign_document_id, uuid4()):
        assert env.client.get(f"/api/documents/{document_id}").status_code == 404
        assert env.client.post(f"/api/documents/{document_id}/retry").status_code == 404
        assert env.client.delete(f"/api/documents/{document_id}").status_code == 404


def test_corrupt_pdf_fails_then_retry_is_accepted(
    env: ApiEnv, monkeypatch: pytest.MonkeyPatch
):
    workspace = env.create_workspace()
    response = env.upload(workspace["id"], "broken.pdf", b"%PDF-1.4 not a valid pdf")
    assert response.status_code == 201
    document_id = response.json()["document"]["id"]

    failed = env.client.get(f"/api/documents/{document_id}").json()
    assert failed["status"] == "failed"
    assert failed["error"]
    assert failed["chunk_count"] == 0

    retried: list[UUID] = []
    original_retry = env.service.retry

    async def spy_retry(target_id: UUID) -> bool:
        retried.append(target_id)
        return await original_retry(target_id)

    monkeypatch.setattr(env.service, "retry", spy_retry)

    retry = env.client.post(f"/api/documents/{document_id}/retry")
    assert retry.status_code == 202
    assert retry.json()["status"] == "failed"
    assert retried == [UUID(document_id)]
    assert env.client.get(f"/api/documents/{document_id}").json()["status"] == "failed"


def test_retry_indexed_document_returns_409(env: ApiEnv):
    workspace = env.create_workspace()
    response = env.upload(workspace["id"], "mixed.pdf", build_pdf(PDF_PAGES))
    assert response.status_code == 201
    document_id = response.json()["document"]["id"]
    assert env.client.get(f"/api/documents/{document_id}").json()["status"] == "indexed"

    retry = env.client.post(f"/api/documents/{document_id}/retry")
    assert retry.status_code == 409


def test_delete_document_returns_204_and_then_404(env: ApiEnv):
    workspace = env.create_workspace()
    response = env.upload(workspace["id"], "mixed.pdf", build_pdf(PDF_PAGES))
    assert response.status_code == 201
    document_id = response.json()["document"]["id"]
    assert env.client.get(f"/api/documents/{document_id}").json()["status"] == "indexed"

    deleted = env.client.delete(f"/api/documents/{document_id}")
    assert deleted.status_code == 204
    assert deleted.content == b""
    assert env.client.get(f"/api/documents/{document_id}").status_code == 404
    assert env.client.get(f"/api/workspaces/{workspace['id']}/documents").json() == []
    assert env.file_store._data == {}


def test_openapi_lists_document_routes(env: ApiEnv):
    response = env.client.get("/api/openapi.json")
    assert response.status_code == 200
    paths = response.json()["paths"]
    assert "/api/workspaces" in paths
    assert "/api/workspaces/{workspace_id}/documents" in paths
    assert "/api/documents/{document_id}" in paths
    assert "/api/documents/{document_id}/retry" in paths
