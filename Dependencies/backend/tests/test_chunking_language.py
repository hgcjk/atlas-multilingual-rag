"""Offline tests for language-boundary chunking and pipeline language wiring."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from uuid import UUID

import pytest
from qdrant_client import QdrantClient, models
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from tokenizers import Tokenizer

from app.core.config import Settings
from app.db.base import Base
from app.ingestion.chunking import PageText, chunk_pages
from app.ingestion.language import detect_language_with_confidence
from app.ingestion.pipeline import IngestionService
from app.models import Chunk, Document, User, Workspace
from app.providers.mock import MockEmbeddingProvider
from app.storage import InMemoryFileStore
from app.vectorstore.qdrant_store import ensure_collection
from tests.helpers import build_pdf, build_tokenizer

warnings.filterwarnings("ignore", message="Payload indexes have no effect")

FRENCH_PARA = (
    "FRENCH paragraphe en français avec plusieurs mots pour dépasser quarante caractères."
)
ENGLISH_PARA = (
    "ENGLISH paragraph in English with enough words to exceed forty characters easily."
)
CHINESE_PARA = (
    "CHINESE 这是一个用来测试语言切换的长段落，它包含足够多的中文字符用于检测语言。"
)
_LANGUAGE_MARKERS = {"FRENCH": "fr", "ENGLISH": "en", "CHINESE": "zh"}


def _marker_detector(text: str) -> tuple[str, float]:
    for marker, language in _LANGUAGE_MARKERS.items():
        if marker in text:
            return language, 0.95
    return "und", 0.0


def _low_confidence_detector(text: str) -> tuple[str, float]:
    if "LOWCONF" in text:
        return "de", 0.5
    if "FRENCH" in text:
        return "fr", 0.95
    return "und", 0.0


def test_detect_language_with_confidence_reports_language_and_score():
    language, confidence = detect_language_with_confidence(
        "Les étudiants français préparent leurs examens de linguistique appliquée."
    )
    assert language == "fr"
    assert confidence > 0.7
    assert detect_language_with_confidence("   ") == ("und", 0.0)


def test_language_switch_at_page_boundaries_closes_chunks():
    pages = [
        PageText(1, FRENCH_PARA),
        PageText(2, ENGLISH_PARA),
        PageText(3, CHINESE_PARA),
    ]
    tokenizer = build_tokenizer([page.text for page in pages])
    chunks = chunk_pages(
        pages,
        tokenizer,
        max_tokens=200,
        overlap_tokens=20,
        detector=_marker_detector,
    )

    assert [chunk.chunk_index for chunk in chunks] == [0, 1, 2]
    assert [chunk.language for chunk in chunks] == ["fr", "en", "zh"]
    assert [chunk.page_number for chunk in chunks] == [1, 2, 3]
    assert "FRENCH" in chunks[0].content
    assert "ENGLISH" in chunks[1].content
    assert "ENGLISH" not in chunks[0].content
    assert "CHINESE" in chunks[2].content
    assert "FRENCH" not in chunks[1].content
    assert "FRENCH" not in chunks[2].content
    assert "ENGLISH" not in chunks[2].content


def test_language_switch_at_paragraph_boundary_within_page():
    text = f"{FRENCH_PARA}\n\n{ENGLISH_PARA}"
    tokenizer = build_tokenizer([text])
    chunks = chunk_pages(
        [PageText(1, text)],
        tokenizer,
        max_tokens=200,
        overlap_tokens=20,
        detector=_marker_detector,
    )

    assert len(chunks) == 2
    assert [chunk.language for chunk in chunks] == ["fr", "en"]
    assert [chunk.page_number for chunk in chunks] == [1, 1]
    assert "FRENCH" in chunks[0].content
    assert "ENGLISH" not in chunks[0].content
    assert "ENGLISH" in chunks[1].content
    assert "FRENCH" not in chunks[1].content


def test_mixed_language_words_in_one_paragraph_do_not_split():
    text = (
        "ENGLISH paragraph that includes a few French words comme bonjour merci "
        "while staying English overall."
    )
    tokenizer = build_tokenizer([text])
    chunks = chunk_pages(
        [PageText(1, text)],
        tokenizer,
        max_tokens=200,
        overlap_tokens=20,
        detector=_marker_detector,
    )

    assert len(chunks) == 1
    assert chunks[0].language == "en"
    assert chunks[0].content == text


def test_short_paragraph_does_not_switch_language():
    short_english = "ENGLISH short note."
    text = f"{FRENCH_PARA}\n\n{short_english}"
    tokenizer = build_tokenizer([text])
    chunks = chunk_pages(
        [PageText(1, text)],
        tokenizer,
        max_tokens=200,
        overlap_tokens=20,
        detector=_marker_detector,
    )

    assert len(chunks) == 1
    assert chunks[0].language == "fr"
    assert "FRENCH" in chunks[0].content
    assert short_english in chunks[0].content


def test_low_confidence_paragraph_does_not_switch_language():
    low_confidence = (
        "LOWCONF langer Absatz mit genügend Wörtern, um die Mindestlänge zu überschreiten."
    )
    text = f"{FRENCH_PARA}\n\n{low_confidence}"
    tokenizer = build_tokenizer([text])
    chunks = chunk_pages(
        [PageText(1, text)],
        tokenizer,
        max_tokens=200,
        overlap_tokens=20,
        detector=_low_confidence_detector,
    )

    assert len(chunks) == 1
    assert chunks[0].language == "fr"
    assert "FRENCH" in chunks[0].content
    assert "LOWCONF" in chunks[0].content


def test_same_language_still_splits_by_max_tokens_with_overlap():
    text = "ENGLISH. a1 a2. b1 b2. c1 c2. d1 d2. e1 e2. f1 f2. g1 g2."
    tokenizer = build_tokenizer([text])
    chunks = chunk_pages(
        [PageText(1, text)],
        tokenizer,
        max_tokens=8,
        overlap_tokens=3,
        detector=_marker_detector,
    )

    assert len(chunks) > 1
    assert all(chunk.language == "en" for chunk in chunks)
    assert all(chunk.page_number == 1 for chunk in chunks)
    assert all(chunk.token_count <= 8 for chunk in chunks)
    assert chunks[0].content.endswith("b1 b2.")
    assert chunks[1].content.startswith("b1 b2.")


def test_split_on_language_change_false_keeps_original_chunking():
    pages = [
        PageText(1, FRENCH_PARA),
        PageText(2, ENGLISH_PARA),
        PageText(3, CHINESE_PARA),
    ]
    tokenizer = build_tokenizer([page.text for page in pages])
    chunks = chunk_pages(
        pages,
        tokenizer,
        max_tokens=200,
        overlap_tokens=20,
        split_on_language_change=False,
        detector=_marker_detector,
    )

    assert len(chunks) == 1
    assert chunks[0].page_number == 1
    assert chunks[0].language is None
    for marker in ("FRENCH", "ENGLISH", "CHINESE"):
        assert marker in chunks[0].content


PIPELINE_FRENCH_LINES = [
    "Les étudiants français préparent leurs examens de linguistique appliquée.",
    "La bibliothèque municipale conserve de nombreux documents anciens.",
    "Le renard brun rapide saute par-dessus le chien paresseux.",
]
PIPELINE_ENGLISH_LINES = [
    "The students prepare their applied linguistics exams with great care.",
    "The municipal library preserves many old historical documents.",
    "The quick brown fox jumps over the lazy dog near the river.",
]
PIPELINE_TEXTS = [*PIPELINE_FRENCH_LINES, *PIPELINE_ENGLISH_LINES]


@dataclass
class PipelineEnv:
    session_factory: sessionmaker
    qdrant: QdrantClient
    settings: Settings
    service: IngestionService
    tokenizer: Tokenizer
    file_store: InMemoryFileStore
    owner_id: UUID
    workspace_id: UUID


@pytest.fixture
def pipeline_env() -> PipelineEnv:
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, expire_on_commit=False)
    settings = Settings(embedding_dim=16, qdrant_collection="test-language")
    qdrant = QdrantClient(":memory:")
    ensure_collection(qdrant, settings)
    tokenizer = build_tokenizer(PIPELINE_TEXTS)
    file_store = InMemoryFileStore()
    with session_factory() as session:
        user = User(email="owner@example.com")
        workspace = Workspace(owner=user, name="main")
        session.add_all([user, workspace])
        session.commit()
        owner_id, workspace_id = user.id, workspace.id
    service = IngestionService(
        session_factory=session_factory,
        qdrant=qdrant,
        embedder=MockEmbeddingProvider(dimension=16),
        tokenizer=tokenizer,
        file_store=file_store,
        settings=settings,
    )
    return PipelineEnv(
        session_factory=session_factory,
        qdrant=qdrant,
        settings=settings,
        service=service,
        tokenizer=tokenizer,
        file_store=file_store,
        owner_id=owner_id,
        workspace_id=workspace_id,
    )


async def test_pipeline_persists_chunk_language_and_matches_qdrant_payload(
    pipeline_env: PipelineEnv,
):
    env = pipeline_env
    pdf = build_pdf(
        [
            [(line, "helv") for line in PIPELINE_FRENCH_LINES],
            [(line, "helv") for line in PIPELINE_ENGLISH_LINES],
        ]
    )
    document, created = env.service.register_upload(
        env.workspace_id, env.owner_id, "bilingual.pdf", pdf
    )
    assert created is True

    await env.service.process(document.id)

    with env.session_factory() as session:
        stored = session.get(Document, document.id)
        assert stored is not None
        assert stored.status == "indexed"
        chunks = list(
            session.scalars(
                select(Chunk).where(Chunk.document_id == document.id).order_by(Chunk.chunk_index)
            ).all()
        )

    assert len(chunks) == 2
    assert [chunk.language for chunk in chunks] == ["fr", "en"]
    assert [chunk.page_number for chunk in chunks] == [1, 2]

    points, _ = env.qdrant.scroll(
        collection_name=env.settings.qdrant_collection,
        scroll_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(value=str(document.id)),
                )
            ]
        ),
        limit=100,
        with_payload=True,
    )
    payload_languages = {point.payload["chunk_id"]: point.payload["language"] for point in points}
    assert len(payload_languages) == len(chunks)
    for chunk in chunks:
        assert payload_languages[str(chunk.id)] == chunk.language
