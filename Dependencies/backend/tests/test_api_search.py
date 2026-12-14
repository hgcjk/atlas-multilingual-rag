"""Offline API tests for POST /api/workspaces/{workspace_id}/search and the search CLI."""

from __future__ import annotations

import asyncio
import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool
from tokenizers import Tokenizer

from app.api import deps
from app.core.config import Settings
from app.db.base import Base
from app.ingestion.pipeline import IngestionService
from app.main import create_app
from app.models import Document, User, Workspace
from app.providers.base import EmbeddingResult, LLMProvider, RerankerProvider
from app.providers.mock import MockEmbeddingProvider, MockLLMProvider, MockRerankerProvider
from app.retrieval.retriever import Retriever
from app.storage import InMemoryFileStore
from app.vectorstore.qdrant_store import ensure_collection
from scripts.search_cli import build_options, parse_args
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

PDF_PAGES: list[list[tuple[str, str]]] = [
    [(FR_PAGE_1, "helv")],
    [(FR_PAGE_2, "helv")],
    [(EN_PAGE_1, "helv")],
    [(EN_PAGE_2, "helv")],
]

HIT_FIELDS = {
    "chunk_id",
    "document_id",
    "filename",
    "page_number",
    "chunk_index",
    "language",
    "content",
    "score",
    "rrf_score",
    "rerank_score",
    "dense_rank",
    "lexical_rank",
}


class FailingEmbedder(MockEmbeddingProvider):
    """Embedder whose query call always fails with a secret in the message."""

    async def embed_query(self, texts: list[str]) -> list[EmbeddingResult]:
        raise RuntimeError("401 Unauthorized for api_key=sk-secret-key body={'input': ['query']}")


@dataclass
class SearchApiEnv:
    app: FastAPI
    client: TestClient
    session_factory: sessionmaker
    settings: Settings
    qdrant: QdrantClient
    tokenizer: Tokenizer
    embedder: MockEmbeddingProvider
    user_id: UUID
    workspace_id: UUID
    other_workspace_id: UUID
    document_id: UUID

    def make_retriever(
        self,
        *,
        embedder: MockEmbeddingProvider | None = None,
        llm: LLMProvider | None = None,
        reranker: RerankerProvider | None = None,
    ) -> Retriever:
        return Retriever(
            session_factory=self.session_factory,
            qdrant=self.qdrant,
            embedder=embedder or self.embedder,
            llm=llm or MockLLMProvider(),
            reranker=reranker or MockRerankerProvider(),
            tokenizer=self.tokenizer,
            settings=self.settings,
        )

    def use_retriever(self, retriever: Retriever) -> None:
        self.app.dependency_overrides[deps.get_retriever] = lambda: retriever

    def search(self, workspace_id: UUID | str, payload: dict):
        return self.client.post(f"/api/workspaces/{workspace_id}/search", json=payload)


@pytest.fixture
def env() -> Iterator[SearchApiEnv]:
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, expire_on_commit=False)
    settings = Settings(embedding_dim=16, qdrant_collection="api_search_test")
    qdrant = QdrantClient(":memory:")
    ensure_collection(qdrant, settings)
    embedder = MockEmbeddingProvider(dimension=16)

    tokenizer_texts = list(DOCUMENTS) + list(QUERIES)
    for text in QUERIES:
        for language in ("en", "fr"):
            tokenizer_texts.append(f"[{language}] {text}")
    tokenizer = build_tokenizer([text.lower() for text in tokenizer_texts])

    with session_factory() as session:
        user = User(email="dev@local")
        other = User(email="other@example.com")
        workspace = Workspace(owner=user, name="Main")
        other_workspace = Workspace(owner=other, name="Foreign")
        session.add_all([user, other, workspace, other_workspace])
        session.commit()
        user_id = user.id
        workspace_id = workspace.id
        other_workspace_id = other_workspace.id

    service = IngestionService(
        session_factory=session_factory,
        qdrant=qdrant,
        embedder=embedder,
        tokenizer=tokenizer,
        file_store=InMemoryFileStore(),
        settings=settings,
        max_tokens=12,
        overlap_tokens=0,
    )
    document, created = service.register_upload(
        workspace_id, user_id, "corpus.pdf", build_pdf(PDF_PAGES)
    )
    assert created is True
    asyncio.run(service.process(document.id))
    with session_factory() as session:
        stored = session.get(Document, document.id)
        assert stored is not None
        assert stored.status == "indexed", stored.error
    document_id = document.id

    retriever = Retriever(
        session_factory=session_factory,
        qdrant=qdrant,
        embedder=embedder,
        llm=MockLLMProvider(),
        reranker=MockRerankerProvider(),
        tokenizer=tokenizer,
        settings=settings,
    )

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
    app.dependency_overrides[deps.get_retriever] = lambda: retriever

    client = TestClient(app)
    yield SearchApiEnv(
        app=app,
        client=client,
        session_factory=session_factory,
        settings=settings,
        qdrant=qdrant,
        tokenizer=tokenizer,
        embedder=embedder,
        user_id=user_id,
        workspace_id=workspace_id,
        other_workspace_id=other_workspace_id,
        document_id=document_id,
    )
    app.dependency_overrides.clear()


def test_search_returns_hits_with_all_fields(env: SearchApiEnv):
    response = env.search(env.workspace_id, {"query": f"  {EN_QUANTUM_QUERY}  "})
    assert response.status_code == 200
    body = response.json()

    hits = body["hits"]
    assert hits
    top = hits[0]
    assert set(top) == HIT_FIELDS
    assert top["document_id"] == str(env.document_id)
    assert top["filename"] == "corpus.pdf"
    assert top["page_number"] == 3
    assert top["language"] == "en"
    assert top["content"] == EN_PAGE_1
    assert top["rerank_score"] is not None
    assert top["score"] == top["rerank_score"]
    assert top["rrf_score"] > 0
    assert top["dense_rank"] is not None
    assert top["lexical_rank"] is not None
    assert UUID(top["chunk_id"])

    debug = body["debug"]
    assert debug["query_language"] == "en"
    assert debug["target_languages"] == ["en", "fr"]
    assert debug["translations"] == {"fr": f"[fr] {EN_QUANTUM_QUERY}"}
    assert set(debug["timings_ms"]) >= {
        "embed",
        "dense",
        "translate",
        "lexical",
        "rerank",
        "total",
    }
    assert debug["warnings"] == []


def test_search_unknown_or_foreign_workspace_returns_404(env: SearchApiEnv):
    missing_id = uuid4()
    for workspace_id in (env.other_workspace_id, missing_id):
        response = env.search(workspace_id, {"query": EN_QUANTUM_QUERY})
        assert response.status_code == 404
        assert response.json()["detail"] == "Workspace not found"


def test_search_validation_errors_return_422(env: SearchApiEnv):
    candidate_k = env.search(
        env.workspace_id,
        {"query": EN_QUANTUM_QUERY, "options": {"top_k": 10, "candidate_k": 5}},
    )
    assert candidate_k.status_code == 422

    for query in ("", "   "):
        empty = env.search(env.workspace_id, {"query": query})
        assert empty.status_code == 422

    too_long = env.search(env.workspace_id, {"query": "x" * 2001})
    assert too_long.status_code == 422


def test_search_provider_failure_returns_502_without_secrets(env: SearchApiEnv):
    env.use_retriever(env.make_retriever(embedder=FailingEmbedder(dimension=16)))

    response = env.search(env.workspace_id, {"query": EN_QUANTUM_QUERY})

    assert response.status_code == 502
    detail = response.json()["detail"]
    assert "RuntimeError" in detail
    assert "key" not in detail.lower()
    assert "sk-secret-key" not in response.text
    assert "Unauthorized" not in response.text


def test_search_options_are_forwarded(env: SearchApiEnv):
    lexical_only = env.search(
        env.workspace_id,
        {"query": EN_QUANTUM_QUERY, "options": {"use_dense": False, "rerank": False}},
    )
    assert lexical_only.status_code == 200
    body = lexical_only.json()
    assert body["hits"]
    assert "embed" not in body["debug"]["timings_ms"]
    assert "dense" not in body["debug"]["timings_ms"]
    assert "rerank" not in body["debug"]["timings_ms"]
    assert all(hit["dense_rank"] is None for hit in body["hits"])
    assert all(hit["lexical_rank"] is not None for hit in body["hits"])
    assert all(hit["rerank_score"] is None for hit in body["hits"])

    dense_only = env.search(
        env.workspace_id,
        {"query": EN_QUANTUM_QUERY, "options": {"use_lexical": False, "top_k": 1}},
    )
    assert dense_only.status_code == 200
    body = dense_only.json()
    assert len(body["hits"]) == 1
    assert "lexical" not in body["debug"]["timings_ms"]
    assert "translate" not in body["debug"]["timings_ms"]
    assert body["debug"]["translations"] == {}
    assert all(hit["lexical_rank"] is None for hit in body["hits"])
    assert all(hit["dense_rank"] is not None for hit in body["hits"])

    filtered = env.search(
        env.workspace_id,
        {"query": EN_GASTRONOMIE_QUERY, "options": {"languages": ["fr"]}},
    )
    assert filtered.status_code == 200
    body = filtered.json()
    assert body["debug"]["target_languages"] == ["fr"]
    assert body["hits"]
    assert all(hit["language"] == "fr" for hit in body["hits"])


def test_openapi_lists_search_route(env: SearchApiEnv):
    response = env.client.get("/api/openapi.json")
    assert response.status_code == 200
    path = response.json()["paths"].get("/api/workspaces/{workspace_id}/search")
    assert path is not None
    assert "post" in path


def test_search_cli_parse_args_flags():
    workspace_id = uuid4()
    args = parse_args(
        [
            "--workspace",
            str(workspace_id),
            "  why quantum?  ",
            "--top-k",
            "7",
            "--no-rerank",
            "--no-translate",
            "--no-dense",
            "--no-lexical",
            "--lang",
            "fr",
            "--lang",
            "en",
        ]
    )
    assert args.workspace == workspace_id
    assert args.query == "why quantum?"
    assert args.top_k == 7
    assert args.languages == ["fr", "en"]

    options = build_options(args)
    assert options.top_k == 7
    assert options.candidate_k >= options.top_k
    assert options.use_dense is False
    assert options.use_lexical is False
    assert options.translate_query is False
    assert options.rerank is False
    assert options.languages == ["fr", "en"]


def test_search_cli_parse_args_defaults_and_errors():
    listing = parse_args([])
    assert listing.workspace is None
    assert listing.query is None

    workspace_id = uuid4()
    defaults = parse_args(["--workspace", str(workspace_id), FR_PLANT_QUERY])
    assert defaults.workspace == workspace_id
    assert defaults.top_k == 5
    assert defaults.languages is None
    options = build_options(defaults)
    assert options.use_dense is True
    assert options.use_lexical is True
    assert options.translate_query is True
    assert options.rerank is True
    assert options.top_k == 5
    assert options.languages is None

    with pytest.raises(SystemExit):
        parse_args(["--workspace", str(workspace_id)])
    with pytest.raises(SystemExit):
        parse_args(["--workspace", "not-a-uuid", "query"])
