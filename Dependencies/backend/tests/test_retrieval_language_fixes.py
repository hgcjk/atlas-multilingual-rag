"""Offline tests for restricted language detection and translation validation."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from uuid import UUID, uuid4

import pytest
from qdrant_client import QdrantClient, models
from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from tokenizers import Tokenizer

from app.core.config import Settings
from app.db.base import Base
from app.ingestion import language as language_module
from app.ingestion.language import detect_language_among
from app.ingestion.lexical import lexical_vector
from app.models import Chunk, Document, User, Workspace
from app.providers.base import LLMProvider
from app.providers.mock import MockEmbeddingProvider, MockLLMProvider, MockRerankerProvider
from app.retrieval.models import SearchOptions
from app.retrieval.retriever import Retriever
from app.vectorstore.qdrant_store import DENSE, LEXICAL, SPARSE, ensure_collection
from tests.helpers import build_tokenizer

warnings.filterwarnings("ignore", message="Payload indexes have no effect")

CHINESE_QUERY = "法国人工智能委员会建议在人工智能领域投入多少公共资金？"
ENGLISH_TRANSLATION = (
    "How much public funding does the French artificial intelligence committee "
    "recommend investing in artificial intelligence?"
)
FRENCH_TRANSLATION = (
    "Combien de fonds publics le comité français de l'intelligence artificielle "
    "recommande-t-il d'investir dans l'intelligence artificielle ?"
)
SHORT_ENGLISH_QUERY = "What is the minimum wage in France in 2026?"

SEEDED_CHUNKS = (
    ("chinese_notes.pdf", "zh", CHINESE_QUERY),
    ("english_notes.pdf", "en", ENGLISH_TRANSLATION),
    ("french_notes.pdf", "fr", FRENCH_TRANSLATION),
)


class SpyQdrantClient(QdrantClient):
    """Qdrant client recording the language filters used by lexical queries."""

    def __init__(self) -> None:
        super().__init__(":memory:")
        self.lexical_languages: list[str] = []

    def query_points(self, *args, **kwargs):  # type: ignore[override]
        if kwargs.get("using") == LEXICAL:
            query_filter = kwargs.get("query_filter")
            if query_filter is not None:
                for condition in query_filter.must or []:
                    if getattr(condition, "key", None) != "language":
                        continue
                    match = getattr(condition, "match", None)
                    value = getattr(match, "value", None)
                    if value is not None:
                        self.lexical_languages.append(str(value))
        return super().query_points(*args, **kwargs)


class ScriptedLLMProvider(MockLLMProvider):
    """LLM fake returning scripted translate_query responses and recording calls."""

    def __init__(self, responses: list[dict[str, str]]) -> None:
        self.calls: list[tuple[str, list[str]]] = []
        self._responses = list(responses)

    async def translate_query(self, query: str, target_languages: list[str]) -> dict[str, str]:
        self.calls.append((query, list(target_languages)))
        if not self._responses:
            raise AssertionError("unexpected translate_query call")
        return dict(self._responses.pop(0))


@dataclass
class LanguageFixEnv:
    session_factory: sessionmaker
    qdrant: SpyQdrantClient
    settings: Settings
    tokenizer: Tokenizer
    workspace_id: UUID

    def make_retriever(self, llm: LLMProvider | None = None) -> Retriever:
        return Retriever(
            session_factory=self.session_factory,
            qdrant=self.qdrant,
            embedder=MockEmbeddingProvider(dimension=16),
            llm=llm or MockLLMProvider(),
            reranker=MockRerankerProvider(),
            tokenizer=self.tokenizer,
            settings=self.settings,
        )


@pytest.fixture
async def env() -> LanguageFixEnv:
    engine: Engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, expire_on_commit=False)
    settings = Settings(embedding_dim=16, qdrant_collection="test_language_fixes")
    qdrant = SpyQdrantClient()
    ensure_collection(qdrant, settings)
    embedder = MockEmbeddingProvider(dimension=16)

    texts = [content for _, _, content in SEEDED_CHUNKS]
    texts.append(CHINESE_QUERY)
    texts.append(ENGLISH_TRANSLATION)
    texts.append(FRENCH_TRANSLATION)
    texts.append(SHORT_ENGLISH_QUERY)
    texts.extend(
        f"[{language}] {SHORT_ENGLISH_QUERY}" for language in ("en", "fr", "zh")
    )
    tokenizer = build_tokenizer([text.lower() for text in texts])

    with session_factory() as session:
        user = User(email="language-fixes@example.com")
        workspace = Workspace(owner=user, name="main")
        session.add_all([user, workspace])
        session.commit()
        owner_id = user.id
        workspace_id = workspace.id

        for index, (filename, language, content) in enumerate(SEEDED_CHUNKS):
            document_id = uuid4()
            chunk_id = uuid4()
            document = Document(
                id=document_id,
                workspace_id=workspace_id,
                owner_id=owner_id,
                filename=filename,
                file_hash=f"hash-{index}",
                status="indexed",
                detected_languages=[language],
            )
            chunk = Chunk(
                id=chunk_id,
                document_id=document_id,
                workspace_id=workspace_id,
                chunk_index=0,
                page_number=1,
                language=language,
                content=content,
                token_count=1,
            )
            session.add_all([document, chunk])
            session.commit()

            embedding = (await embedder.embed([content]))[0]
            vector: dict = {DENSE: embedding.dense}
            indices, values = lexical_vector(tokenizer, content)
            if indices:
                vector[LEXICAL] = models.SparseVector(indices=indices, values=values)
            if embedding.sparse is not None:
                sparse_items = sorted(embedding.sparse.items())
                vector[SPARSE] = models.SparseVector(
                    indices=[token_id for token_id, _ in sparse_items],
                    values=[float(weight) for _, weight in sparse_items],
                )
            qdrant.upsert(
                collection_name=settings.qdrant_collection,
                points=[
                    models.PointStruct(
                        id=str(chunk_id),
                        vector=vector,
                        payload={
                            "chunk_id": str(chunk_id),
                            "workspace_id": str(workspace_id),
                            "document_id": str(document_id),
                            "owner_id": str(owner_id),
                            "language": language,
                            "page_number": 1,
                            "chunk_index": 0,
                        },
                    )
                ],
                wait=True,
            )

    return LanguageFixEnv(
        session_factory=session_factory,
        qdrant=qdrant,
        settings=settings,
        tokenizer=tokenizer,
        workspace_id=workspace_id,
    )


def test_detect_language_among_recognizes_candidate_language() -> None:
    text = "Les étudiants français préparent leurs examens de linguistique appliquée."

    language, confidence = detect_language_among(text, ["en", "fr", "de"])

    assert language == "fr"
    assert confidence >= 0.5


def test_detect_language_among_boundary_candidate_counts() -> None:
    text = "Bonjour tout le monde, comment allez-vous aujourd'hui ?"

    assert detect_language_among(text, []) == ("und", 0.0)
    assert detect_language_among(text, ["zz", "not-a-code"]) == ("und", 0.0)
    assert detect_language_among(text, ["fr"]) == ("fr", 1.0)
    assert detect_language_among(text, ["fr", "zz"]) == ("fr", 1.0)


def test_detect_language_among_ignores_unknown_codes() -> None:
    text = "Les étudiants français préparent leurs examens de linguistique appliquée."

    language, confidence = detect_language_among(text, ["xx", "fr", "unknown"])

    assert language == "fr"
    assert confidence > 0.7


def test_detect_language_among_returns_und_below_min_confidence() -> None:
    language, confidence = detect_language_among(
        SHORT_ENGLISH_QUERY, ["en", "fr", "zh"], min_confidence=0.99
    )

    assert language == "und"
    assert confidence < 0.99


def test_detect_language_among_caches_detector_per_candidate_set(monkeypatch) -> None:
    language_module._detector_for_codes.cache_clear()
    original = language_module.LanguageDetectorBuilder.from_languages
    build_calls = 0

    def counting_from_languages(*languages):
        nonlocal build_calls
        build_calls += 1
        return original(*languages)

    monkeypatch.setattr(
        language_module.LanguageDetectorBuilder,
        "from_languages",
        counting_from_languages,
    )
    text = "Bonjour, je m'appelle Camille et j'habite à Paris depuis plusieurs années."
    try:
        first = detect_language_among(text, ["fr", "en"])
        second = detect_language_among(text, ["en", "fr", "zz"])

        assert first[0] == "fr"
        assert second[0] == "fr"
        assert build_calls == 1
    finally:
        language_module._detector_for_codes.cache_clear()


async def test_short_english_question_is_en_and_skips_en_translation(
    env: LanguageFixEnv,
) -> None:
    retriever = env.make_retriever()

    result = await retriever.search(
        env.workspace_id, SHORT_ENGLISH_QUERY, SearchOptions(rerank=False)
    )

    assert result.debug.query_language == "en"
    assert result.debug.target_languages == ["en", "fr", "zh"]
    assert "en" not in result.debug.translations
    assert set(result.debug.translations) == {"fr", "zh"}
    assert result.debug.warnings == []


async def test_wrong_translation_retries_only_failed_language(
    env: LanguageFixEnv,
) -> None:
    llm = ScriptedLLMProvider(
        [
            {"en": ENGLISH_TRANSLATION, "fr": CHINESE_QUERY},
            {"fr": FRENCH_TRANSLATION},
        ]
    )
    retriever = env.make_retriever(llm=llm)

    result = await retriever.search(
        env.workspace_id,
        CHINESE_QUERY,
        SearchOptions(use_dense=False, rerank=False, top_k=10),
    )

    assert llm.calls == [
        (CHINESE_QUERY, ["en", "fr"]),
        (CHINESE_QUERY, ["fr"]),
    ]
    assert result.debug.query_language == "zh"
    assert result.debug.translations == {
        "en": ENGLISH_TRANSLATION,
        "fr": FRENCH_TRANSLATION,
    }
    assert result.debug.warnings == []
    assert {hit.language for hit in result.hits} == {"en", "fr", "zh"}


async def test_translation_failing_twice_warns_and_skips_lexical_channel(
    env: LanguageFixEnv,
) -> None:
    llm = ScriptedLLMProvider(
        [
            {"en": ENGLISH_TRANSLATION, "fr": CHINESE_QUERY},
            {"fr": CHINESE_QUERY},
        ]
    )
    retriever = env.make_retriever(llm=llm)

    result = await retriever.search(
        env.workspace_id,
        CHINESE_QUERY,
        SearchOptions(use_dense=False, rerank=False, top_k=10),
    )

    assert llm.calls == [
        (CHINESE_QUERY, ["en", "fr"]),
        (CHINESE_QUERY, ["fr"]),
    ]
    assert result.debug.translations == {"en": ENGLISH_TRANSLATION}
    assert "translation to fr looks wrong; lexical channel skipped for fr" in (
        result.debug.warnings
    )
    assert "fr" not in env.qdrant.lexical_languages
    assert {"en", "zh"} <= set(env.qdrant.lexical_languages)
    assert {hit.language for hit in result.hits} == {"en", "zh"}


async def test_failed_translation_is_not_cached(env: LanguageFixEnv) -> None:
    llm = ScriptedLLMProvider(
        [
            {"en": ENGLISH_TRANSLATION, "fr": CHINESE_QUERY},
            {"fr": CHINESE_QUERY},
            {"en": ENGLISH_TRANSLATION, "fr": CHINESE_QUERY},
            {"fr": CHINESE_QUERY},
        ]
    )
    retriever = env.make_retriever(llm=llm)
    options = SearchOptions(use_dense=False, rerank=False, translate_query=True)

    first = await retriever.search(env.workspace_id, CHINESE_QUERY, options)
    second = await retriever.search(env.workspace_id, CHINESE_QUERY, options)

    assert len(llm.calls) == 4
    assert llm.calls[0] == (CHINESE_QUERY, ["en", "fr"])
    assert llm.calls[1] == (CHINESE_QUERY, ["fr"])
    assert llm.calls[2] == (CHINESE_QUERY, ["en", "fr"])
    assert llm.calls[3] == (CHINESE_QUERY, ["fr"])
    assert first.debug.translations == {"en": ENGLISH_TRANSLATION}
    assert second.debug.translations == {"en": ENGLISH_TRANSLATION}
    assert any(
        warning == "translation to fr looks wrong; lexical channel skipped for fr"
        for warning in second.debug.warnings
    )
