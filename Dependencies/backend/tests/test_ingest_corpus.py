"""Offline tests for the corpus bulk-ingest script (SQLite memory + in-memory Qdrant)."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

import pytest
from qdrant_client import QdrantClient
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.config import Settings
from app.db.base import Base
from app.ingestion.pipeline import IngestionService
from app.models import Chunk, Document, User, Workspace
from app.providers.mock import MockEmbeddingProvider
from app.storage import InMemoryFileStore
from app.vectorstore.qdrant_store import ensure_collection
from scripts.ingest_corpus import (
    FileOutcome,
    filter_corpus_files,
    find_registry_mismatches,
    ingest_files,
    parse_sources_table,
    scan_corpus_files,
)
from tests.helpers import build_pdf, build_tokenizer

warnings.filterwarnings("ignore", message="Payload indexes have no effect")

BACKEND_ROOT = Path(__file__).resolve().parents[1]

SOURCES_TABLE = """# Corpus sources

Intro text before the table.

| File | Lang | Group | Document | Source URL | Downloaded | Licence |
|---|---|---|---|---|---|---|
| en/381137eng.pdf | en | unesco-ai-ethics | UNESCO doc | https://x/a | 2026-12-14 | CC BY |
| zh/notes.txt | zh | — | Chinese notes | https://x/b | 2026-12-14 | Public |
"""

PDF_PAGES: list[list[tuple[str, str]]] = [
    [("Le renard brun rapide saute par-dessus le chien paresseux.", "helv")],
    [("The quick brown fox jumps over the lazy dog.", "helv")],
]
NOTES_TEXT = "Les etudiants preparent leurs examens avec beaucoup de serieux."
TEST_TEXTS = [text for page in PDF_PAGES for text, _ in page] + [NOTES_TEXT]


def test_parse_sources_table_returns_rows_keyed_by_file():
    parsed = parse_sources_table(SOURCES_TABLE)
    assert list(parsed) == ["en/381137eng.pdf", "zh/notes.txt"]
    row = parsed["en/381137eng.pdf"]
    assert row["File"] == "en/381137eng.pdf"
    assert row["Lang"] == "en"
    assert row["Group"] == "unesco-ai-ethics"
    assert row["Document"] == "UNESCO doc"
    assert row["Source URL"] == "https://x/a"
    assert row["Downloaded"] == "2026-12-14"
    assert row["Licence"] == "CC BY"
    assert parsed["zh/notes.txt"]["Group"] == "—"


def test_parse_sources_table_tolerates_extra_spaces_and_alignment_row():
    text = (
        "|   File   |  Lang | Group |\n"
        "| :------- | ----: | :---: |\n"
        "|   fr/doc.pdf   |  fr   |  grp  |\n"
    )
    parsed = parse_sources_table(text)
    assert parsed == {
        "fr/doc.pdf": {"File": "fr/doc.pdf", "Lang": "fr", "Group": "grp"}
    }


@pytest.mark.parametrize(
    "text",
    [
        "",
        "no table here",
        "| File | Lang | Group |\n|---|---|---|\n",
    ],
)
def test_parse_sources_table_returns_empty_mapping(text: str):
    assert parse_sources_table(text) == {}


def test_parse_sources_table_reads_repository_sources_file():
    sources_path = BACKEND_ROOT.parent.parent / "corpus" / "SOURCES.md"
    parsed = parse_sources_table(sources_path.read_text(encoding="utf-8"))
    assert "en/381137eng.pdf" in parsed
    assert parsed["en/381137eng.pdf"]["Lang"] == "en"
    assert "Group" in parsed["en/381137eng.pdf"]


def test_filter_corpus_files_keeps_supported_documents_sorted():
    paths = [
        "zh/b.txt",
        "en/a.pdf",
        "other/c.md",
        "README.md",
        "SOURCES.md",
        "en/.gitkeep",
        "en/image.png",
        "fr/notes.PDF",
        "en\\windows.txt",
    ]
    assert filter_corpus_files(paths) == [
        "en/a.pdf",
        "en/windows.txt",
        "fr/notes.PDF",
        "other/c.md",
        "zh/b.txt",
    ]


def test_scan_corpus_files_filters_existing_project_directory():
    # The tests directory only holds .py files, so no corpus documents are found.
    assert scan_corpus_files(BACKEND_ROOT / "tests") == []
    assert scan_corpus_files(BACKEND_ROOT / "does_not_exist") == []


def test_find_registry_mismatches_reports_both_directions():
    sources = {
        "en/a.pdf": {"File": "en/a.pdf", "Group": "g"},
        "fr/missing.pdf": {"File": "fr/missing.pdf", "Group": "g"},
    }
    unregistered, missing = find_registry_mismatches(["en/a.pdf", "zh/new.txt"], sources)
    assert unregistered == ["zh/new.txt"]
    assert missing == ["fr/missing.pdf"]


@dataclass
class IngestEnv:
    session_factory: sessionmaker
    service: IngestionService
    qdrant: QdrantClient
    settings: Settings
    owner_id: UUID
    workspace_id: UUID
    items: list[tuple[str, bytes]]
    sources: dict[str, dict[str, str]]


@pytest.fixture
def env() -> IngestEnv:
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, expire_on_commit=False)
    settings = Settings(embedding_dim=16, qdrant_collection="ingest_corpus_test")
    qdrant = QdrantClient(":memory:")
    ensure_collection(qdrant, settings)
    service = IngestionService(
        session_factory=session_factory,
        qdrant=qdrant,
        embedder=MockEmbeddingProvider(dimension=16),
        tokenizer=build_tokenizer(TEST_TEXTS),
        file_store=InMemoryFileStore(),
        settings=settings,
        max_tokens=25,
        overlap_tokens=5,
    )
    with session_factory() as session:
        user = User(email="dev@local")
        workspace = Workspace(owner=user, name="atlas-corpus")
        session.add_all([user, workspace])
        session.commit()
        owner_id, workspace_id = user.id, workspace.id
    items = [
        ("en/mixed.pdf", build_pdf(PDF_PAGES)),
        ("fr/notes.txt", NOTES_TEXT.encode("utf-8")),
    ]
    sources = {
        "en/mixed.pdf": {"File": "en/mixed.pdf", "Lang": "en", "Group": "shared-group"},
        "fr/notes.txt": {"File": "fr/notes.txt", "Lang": "fr", "Group": "shared-group"},
    }
    return IngestEnv(
        session_factory=session_factory,
        service=service,
        qdrant=qdrant,
        settings=settings,
        owner_id=owner_id,
        workspace_id=workspace_id,
        items=items,
        sources=sources,
    )


async def test_ingest_files_end_to_end_and_skips_on_rerun(env: IngestEnv):
    outcomes: list[FileOutcome] = []
    first = await ingest_files(
        env.service,
        env.session_factory,
        env.workspace_id,
        env.owner_id,
        env.items,
        concurrency=2,
        sources=env.sources,
        on_result=outcomes.append,
    )

    assert first.total_files == 2
    assert first.ingested == 2
    assert first.skipped == 0
    assert first.failed == 0
    assert first.total_chunks > 0
    assert first.total_chunks == sum(first.chunks_by_language.values())
    assert first.files_by_group == {"shared-group": 2}

    assert len(outcomes) == 2
    assert {outcome.status for outcome in outcomes} == {"indexed"}
    assert {outcome.rel_path for outcome in outcomes} == {"en/mixed.pdf", "fr/notes.txt"}
    for outcome in outcomes:
        assert outcome.page_count is not None
        assert outcome.chunk_count > 0
        assert outcome.error is None
        assert outcome.elapsed_seconds >= 0

    with env.session_factory() as session:
        chunk_count = session.scalar(select(func.count(Chunk.id))) or 0
        statuses = list(session.scalars(select(Document.status)))
    assert chunk_count == first.total_chunks
    assert statuses == ["indexed", "indexed"]
    point_count = env.qdrant.count(env.settings.qdrant_collection, exact=True).count
    assert point_count == first.total_chunks

    second_outcomes: list[FileOutcome] = []
    second = await ingest_files(
        env.service,
        env.session_factory,
        env.workspace_id,
        env.owner_id,
        env.items,
        concurrency=2,
        sources=env.sources,
        on_result=second_outcomes.append,
    )

    assert second.total_files == 2
    assert second.ingested == 0
    assert second.skipped == 2
    assert second.failed == 0
    assert second.total_chunks == first.total_chunks
    assert second.chunks_by_language == first.chunks_by_language
    assert second.files_by_group == {"shared-group": 2}
    assert {outcome.status for outcome in second_outcomes} == {"skipped"}


async def test_ingest_files_counts_failures_without_raising(env: IngestEnv):
    items = [("en/broken.pdf", b"%PDF-1.4 not a valid pdf")]
    outcomes: list[FileOutcome] = []
    summary = await ingest_files(
        env.service,
        env.session_factory,
        env.workspace_id,
        env.owner_id,
        items,
        concurrency=2,
        sources={},
        on_result=outcomes.append,
    )
    assert summary.total_files == 1
    assert summary.ingested == 0
    assert summary.skipped == 0
    assert summary.failed == 1
    assert summary.total_chunks == 0
    assert len(outcomes) == 1
    assert outcomes[0].status == "failed"
    assert outcomes[0].error is not None
    assert summary.files_by_group == {"(unlisted)": 1}
