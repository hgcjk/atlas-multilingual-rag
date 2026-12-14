"""Offline tests for reciprocal rank fusion and the hybrid Retriever."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError
from qdrant_client import QdrantClient, models
from sqlalchemy import Engine, create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from tokenizers import Tokenizer

from app.core.config import Settings
from app.db.base import Base
from app.ingestion.pipeline import IngestionService
from app.models import Chunk, Document, User, Workspace
from app.providers.base import LLMProvider, RerankerProvider, RerankResult
from app.providers.mock import MockEmbeddingProvider, MockLLMProvider, MockRerankerProvider
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.models import SearchOptions
from app.retrieval.retriever import Retriever
from app.storage import InMemoryFileStore
from app.vectorstore.qdrant_store import DENSE, ensure_collection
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


class SpyLLMProvider(MockLLMProvider):
    """Mock LLM recording translate_query calls."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str]]] = []

    async def translate_query(self, query: str, target_languages: list[str]) -> dict[str, str]:
        self.calls.append((query, list(target_languages)))
        return await super().translate_query(query, target_languages)


class FailingLLMProvider(MockLLMProvider):
    """Mock LLM whose translation call always fails."""

    async def translate_query(self, query: str, target_languages: list[str]) -> dict[str, str]:
        raise RuntimeError("translation unavailable")


class FailingRerankerProvider(MockRerankerProvider):
    """Mock reranker whose rerank call always fails."""

    async def rerank(
        self, query: str, documents: list[str], top_n: int | None = None
    ) -> list[RerankResult]:
        raise RuntimeError("reranker unavailable")


@dataclass
class RetrievalEnv:
    session_factory: sessionmaker
    qdrant: QdrantClient
    settings: Settings
    embedder: MockEmbeddingProvider
    tokenizer: Tokenizer
    owner_id: UUID
    workspace_id: UUID
    other_workspace_id: UUID
    empty_workspace_id: UUID
    fr_document_id: UUID
    en_document_id: UUID
    distractor_document_id: UUID

    def make_retriever(
        self,
        *,
        llm: LLMProvider | None = None,
        reranker: RerankerProvider | None = None,
    ) -> Retriever:
        return Retriever(
            session_factory=self.session_factory,
            qdrant=self.qdrant,
            embedder=self.embedder,
            llm=llm or MockLLMProvider(),
            reranker=reranker or MockRerankerProvider(),
            tokenizer=self.tokenizer,
            settings=self.settings,
        )

    def get_chunk(self, chunk_id: UUID) -> Chunk | None:
        with self.session_factory() as session:
            return session.get(Chunk, chunk_id)


@pytest.fixture
async def env() -> RetrievalEnv:
    engine: Engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, expire_on_commit=False)
    settings = Settings(embedding_dim=16, qdrant_collection="test_retrieval")
    qdrant = QdrantClient(":memory:")
    ensure_collection(qdrant, settings)
    embedder = MockEmbeddingProvider(dimension=16)

    tokenizer_texts = list(DOCUMENTS) + list(QUERIES)
    tokenizer_texts += [f"[{language}] {query}" for query in QUERIES for language in ("en", "fr")]
    tokenizer = build_tokenizer([text.lower() for text in tokenizer_texts])

    file_store = InMemoryFileStore()
    with session_factory() as session:
        user = User(email="retrieval-owner@example.com")
        main = Workspace(owner=user, name="main")
        other = Workspace(owner=user, name="other")
        empty = Workspace(owner=user, name="empty")
        session.add_all([user, main, other, empty])
        session.commit()
        owner_id = user.id
        workspace_id = main.id
        other_workspace_id = other.id
        empty_workspace_id = empty.id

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

    async def ingest(workspace_id: UUID, filename: str, pages: list) -> UUID:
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
        workspace_id,
        "french_guide.pdf",
        [[(FR_PAGE_1, "helv")], [(FR_PAGE_2, "helv")]],
    )
    en_document_id = await ingest(
        workspace_id,
        "english_notes.pdf",
        [[(EN_PAGE_1, "helv")], [(EN_PAGE_2, "helv")]],
    )
    distractor_document_id = await ingest(
        other_workspace_id,
        "distractor.pdf",
        [[(FR_PAGE_1, "helv")], [(EN_PAGE_1, "helv")]],
    )

    return RetrievalEnv(
        session_factory=session_factory,
        qdrant=qdrant,
        settings=settings,
        embedder=embedder,
        tokenizer=tokenizer,
        owner_id=owner_id,
        workspace_id=workspace_id,
        other_workspace_id=other_workspace_id,
        empty_workspace_id=empty_workspace_id,
        fr_document_id=fr_document_id,
        en_document_id=en_document_id,
        distractor_document_id=distractor_document_id,
    )


def test_rrf_manual_example() -> None:
    rankings = {"dense": ["a", "b", "c"], "lexical:fr": ["c", "b"]}

    fused = reciprocal_rank_fusion(rankings, k=60)

    assert [item for item, _ in fused] == ["c", "b", "a"]
    scores = dict(fused)
    assert scores["a"] == pytest.approx(1 / 61)
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 62)
    assert scores["c"] == pytest.approx(1 / 63 + 1 / 61)


def test_rrf_weights_and_default_weight() -> None:
    rankings = {"dense": ["a", "b"], "lexical:fr": ["b", "a"]}

    fused = reciprocal_rank_fusion(
        rankings, k=60, weights={"dense": 2.0, "lexical:fr": 1.0}
    )
    assert [item for item, _ in fused] == ["a", "b"]
    scores = dict(fused)
    assert scores["a"] == pytest.approx(2 / 61 + 1 / 62)
    assert scores["b"] == pytest.approx(2 / 62 + 1 / 61)

    default_weighted = reciprocal_rank_fusion(rankings, k=60, weights={"dense": 3.0})
    assert [item for item, _ in default_weighted] == ["a", "b"]


def test_rrf_duplicate_ids_within_channel_count_once() -> None:
    fused = reciprocal_rank_fusion({"dense": ["a", "a", "b"]}, k=60)

    assert [item for item, _ in fused] == ["a", "b"]
    scores = dict(fused)
    assert scores["a"] == pytest.approx(1 / 61)
    assert scores["b"] == pytest.approx(1 / 63)


def test_rrf_ties_are_ordered_by_id() -> None:
    fused = reciprocal_rank_fusion({"dense": ["b", "a"], "lexical:fr": ["a", "b"]}, k=60)

    assert [item for item, _ in fused] == ["a", "b"]
    assert dict(fused)["a"] == pytest.approx(1 / 61 + 1 / 62)


def test_search_options_validation() -> None:
    with pytest.raises(ValidationError):
        SearchOptions(top_k=10, candidate_k=5)
    with pytest.raises(ValidationError):
        SearchOptions(top_k=0)
    with pytest.raises(ValidationError):
        SearchOptions(candidate_k=0)
    with pytest.raises(ValidationError):
        SearchOptions(top_k=51)
    with pytest.raises(ValidationError):
        SearchOptions(candidate_k=201)


async def test_search_isolates_workspace_and_returns_all_hit_fields(
    env: RetrievalEnv,
) -> None:
    retriever = env.make_retriever()

    result = await retriever.search(env.workspace_id, EN_QUANTUM_QUERY, SearchOptions(top_k=10))

    assert result.hits
    allowed_documents = {env.fr_document_id, env.en_document_id}
    assert {hit.document_id for hit in result.hits} <= allowed_documents
    assert all(hit.filename != "distractor.pdf" for hit in result.hits)
    assert result.debug.query_language == "en"
    assert result.debug.target_languages == ["en", "fr"]
    assert result.debug.warnings == []
    assert set(result.debug.timings_ms) >= {
        "embed",
        "dense",
        "translate",
        "lexical",
        "rerank",
        "total",
    }

    top = result.hits[0]
    assert set(type(top).model_fields) == {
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
    assert top.filename == "english_notes.pdf"
    assert top.page_number == 1
    assert top.language == "en"
    assert top.rerank_score is not None
    assert top.score == top.rerank_score
    assert top.rrf_score > 0
    assert top.dense_rank is not None
    assert top.lexical_rank is not None

    stored = env.get_chunk(top.chunk_id)
    assert stored is not None
    assert stored.workspace_id == env.workspace_id
    assert top.filename == "english_notes.pdf"
    assert top.page_number == stored.page_number
    assert top.chunk_index == stored.chunk_index
    assert top.language == stored.language
    assert top.content == stored.content


async def test_translate_query_called_once_for_needed_languages(env: RetrievalEnv) -> None:
    llm = SpyLLMProvider()
    retriever = env.make_retriever(llm=llm)

    result = await retriever.search(env.workspace_id, EN_GASTRONOMIE_QUERY)

    assert result.debug.query_language == "en"
    assert result.debug.target_languages == ["en", "fr"]
    assert llm.calls == [(EN_GASTRONOMIE_QUERY, ["fr"])]
    assert result.debug.translations == {"fr": f"[fr] {EN_GASTRONOMIE_QUERY}"}
    assert "translate" in result.debug.timings_ms
    french_hit = next(
        hit
        for hit in result.hits
        if hit.document_id == env.fr_document_id and "gastronomie" in hit.content
    )
    assert french_hit.lexical_rank is not None


async def test_lexical_queries_are_filtered_by_language(env: RetrievalEnv) -> None:
    retriever = env.make_retriever()

    result = await retriever.search(
        env.workspace_id,
        EN_GASTRONOMIE_QUERY,
        SearchOptions(use_dense=False, translate_query=False),
    )

    # "gastronomie" only appears in the French document. Without the language filter
    # the English lexical query would match it; with the filter there are no hits.
    assert result.debug.query_language == "en"
    assert result.debug.target_languages == ["en", "fr"]
    assert result.debug.translations == {}
    assert "translate" not in result.debug.timings_ms
    assert result.hits == []


async def test_search_uses_original_query_for_query_language(env: RetrievalEnv) -> None:
    llm = SpyLLMProvider()
    retriever = env.make_retriever(llm=llm)

    result = await retriever.search(
        env.workspace_id,
        FR_PLANT_QUERY,
        SearchOptions(use_dense=False),
    )

    assert result.debug.query_language == "fr"
    assert result.debug.target_languages == ["en", "fr"]
    assert llm.calls == [(FR_PLANT_QUERY, ["en"])]
    assert result.debug.translations == {"en": f"[en] {FR_PLANT_QUERY}"}
    assert result.hits
    assert all(hit.language == "fr" for hit in result.hits)
    top = result.hits[0]
    assert top.filename == "french_guide.pdf"
    assert top.page_number == 2
    assert top.dense_rank is None
    assert top.lexical_rank == 1


async def test_dense_channel_can_be_disabled(env: RetrievalEnv) -> None:
    retriever = env.make_retriever()

    result = await retriever.search(
        env.workspace_id, EN_QUANTUM_QUERY, SearchOptions(use_dense=False)
    )

    assert result.hits
    assert "embed" not in result.debug.timings_ms
    assert "dense" not in result.debug.timings_ms
    assert "lexical" in result.debug.timings_ms
    assert all(hit.dense_rank is None for hit in result.hits)
    assert all(hit.lexical_rank is not None for hit in result.hits)
    assert all(hit.language == "en" for hit in result.hits)


async def test_lexical_channel_can_be_disabled(env: RetrievalEnv) -> None:
    llm = SpyLLMProvider()
    retriever = env.make_retriever(llm=llm)

    result = await retriever.search(
        env.workspace_id, EN_QUANTUM_QUERY, SearchOptions(use_lexical=False)
    )

    assert result.hits
    assert "lexical" not in result.debug.timings_ms
    assert "translate" not in result.debug.timings_ms
    assert result.debug.translations == {}
    assert llm.calls == []
    assert all(hit.lexical_rank is None for hit in result.hits)
    assert all(hit.dense_rank is not None for hit in result.hits)


async def test_rerank_can_be_disabled(env: RetrievalEnv) -> None:
    retriever = env.make_retriever()

    result = await retriever.search(
        env.workspace_id,
        EN_QUANTUM_QUERY,
        SearchOptions(rerank=False, top_k=10),
    )

    assert result.hits
    assert "rerank" not in result.debug.timings_ms
    assert all(hit.rerank_score is None for hit in result.hits)
    assert all(hit.score == hit.rrf_score for hit in result.hits)
    scores = [hit.rrf_score for hit in result.hits]
    assert scores == sorted(scores, reverse=True)


async def test_languages_filter_limits_results(env: RetrievalEnv) -> None:
    retriever = env.make_retriever()

    result = await retriever.search(
        env.workspace_id,
        EN_GASTRONOMIE_QUERY,
        SearchOptions(languages=["fr"]),
    )

    assert result.debug.target_languages == ["fr"]
    assert result.hits
    assert all(hit.language == "fr" for hit in result.hits)
    assert all(hit.document_id == env.fr_document_id for hit in result.hits)


async def test_document_ids_filter_limits_results(env: RetrievalEnv) -> None:
    retriever = env.make_retriever()

    result = await retriever.search(
        env.workspace_id,
        EN_GASTRONOMIE_QUERY,
        SearchOptions(document_ids=[env.en_document_id]),
    )

    assert result.debug.target_languages == ["en", "fr"]
    assert result.hits
    assert all(hit.document_id == env.en_document_id for hit in result.hits)
    assert all(hit.filename == "english_notes.pdf" for hit in result.hits)
    assert all(hit.language == "en" for hit in result.hits)


async def test_translation_failure_warns_and_keeps_results(env: RetrievalEnv) -> None:
    retriever = env.make_retriever(llm=FailingLLMProvider())

    result = await retriever.search(
        env.workspace_id,
        EN_QUANTUM_QUERY,
        SearchOptions(use_dense=False, top_k=10),
    )

    assert any(warning.startswith("translation failed:") for warning in result.debug.warnings)
    assert result.debug.translations == {}
    assert "translate" in result.debug.timings_ms
    assert result.hits
    assert all(hit.language == "en" for hit in result.hits)
    assert all(hit.dense_rank is None for hit in result.hits)


async def test_rerank_failure_warns_and_falls_back_to_rrf_order(env: RetrievalEnv) -> None:
    retriever = env.make_retriever(reranker=FailingRerankerProvider())

    result = await retriever.search(
        env.workspace_id,
        EN_QUANTUM_QUERY,
        SearchOptions(top_k=10),
    )

    assert any(warning.startswith("rerank failed:") for warning in result.debug.warnings)
    assert "rerank" in result.debug.timings_ms
    assert result.hits
    assert all(hit.rerank_score is None for hit in result.hits)
    assert all(hit.score == hit.rrf_score for hit in result.hits)
    rrf_scores = [hit.rrf_score for hit in result.hits]
    assert rrf_scores == sorted(rrf_scores, reverse=True)


async def test_search_rejects_empty_query(env: RetrievalEnv) -> None:
    retriever = env.make_retriever()

    with pytest.raises(ValueError):
        await retriever.search(env.workspace_id, "   ")


async def test_search_empty_workspace_returns_empty_hits(env: RetrievalEnv) -> None:
    retriever = env.make_retriever()

    result = await retriever.search(env.empty_workspace_id, EN_QUANTUM_QUERY)

    assert result.hits == []
    assert result.debug.target_languages == []
    assert result.debug.warnings == []
    assert "total" in result.debug.timings_ms


async def test_search_discards_qdrant_point_missing_from_postgres(
    env: RetrievalEnv,
) -> None:
    stray_id = uuid4()
    embedded = await env.embedder.embed_query([EN_QUANTUM_QUERY])
    env.qdrant.upsert(
        collection_name=env.settings.qdrant_collection,
        points=[
            models.PointStruct(
                id=str(stray_id),
                vector={DENSE: embedded[0].dense},
                payload={
                    "chunk_id": str(stray_id),
                    "workspace_id": str(env.workspace_id),
                    "document_id": str(env.en_document_id),
                    "owner_id": str(env.owner_id),
                    "language": "en",
                    "page_number": 1,
                    "chunk_index": 99,
                },
            )
        ],
        wait=True,
    )
    retriever = env.make_retriever()

    result = await retriever.search(
        env.workspace_id,
        EN_QUANTUM_QUERY,
        SearchOptions(top_k=10, rerank=False),
    )

    assert stray_id not in {hit.chunk_id for hit in result.hits}
    assert any("discarded" in warning for warning in result.debug.warnings)


async def test_search_discards_chunk_from_other_workspace(env: RetrievalEnv) -> None:
    with env.session_factory() as session:
        other_chunk = session.scalars(
            select(Chunk).where(Chunk.workspace_id == env.other_workspace_id)
        ).first()
        assert other_chunk is not None
        forged_id = other_chunk.id
    embedded = await env.embedder.embed_query([EN_QUANTUM_QUERY])
    env.qdrant.upsert(
        collection_name=env.settings.qdrant_collection,
        points=[
            models.PointStruct(
                id=str(forged_id),
                vector={DENSE: embedded[0].dense},
                payload={
                    "chunk_id": str(forged_id),
                    "workspace_id": str(env.workspace_id),
                    "document_id": str(env.distractor_document_id),
                    "owner_id": str(env.owner_id),
                    "language": "en",
                    "page_number": 1,
                    "chunk_index": 0,
                },
            )
        ],
        wait=True,
    )
    retriever = env.make_retriever()

    result = await retriever.search(
        env.workspace_id,
        EN_QUANTUM_QUERY,
        SearchOptions(top_k=10, rerank=False),
    )

    assert forged_id not in {hit.chunk_id for hit in result.hits}
    assert any("discarded" in warning for warning in result.debug.warnings)
