"""Bulk-ingest a corpus directory into an Atlas workspace.

Usage (from backend/):
    python -m scripts.ingest_corpus [--corpus ../../corpus] [--workspace-name atlas-corpus]
        [--contextual-headers] [--dry-run] [--only en/381137eng.pdf ...] [--concurrency 2]
"""

from __future__ import annotations

import argparse
import asyncio
import re
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import sessionmaker

from app.api.deps import get_ingestion_service, get_or_create_dev_user
from app.db.session import get_sessionmaker
from app.ingestion.parsing import file_sha256
from app.ingestion.pipeline import IngestionService
from app.models.tables import Chunk, Document, Workspace
from app.providers.factory import get_embedding

_CORPUS_EXTENSIONS = {".pdf", ".txt", ".md"}
_IGNORED_NAMES = {"README.md", "SOURCES.md", ".gitkeep"}
_SEPARATOR_CELL = re.compile(r"^:?-+:?$")


def _is_separator_row(cells: Sequence[str]) -> bool:
    """Return whether a parsed table row is a Markdown header separator."""
    return bool(cells) and all(_SEPARATOR_CELL.match(cell) for cell in cells)


def clean_document_title(value: str) -> str:
    """Strip Markdown italic markers and surrounding whitespace from a Document cell."""
    return value.replace("*", "").strip()


def parse_sources_table(text: str) -> dict[str, dict[str, str]]:
    """Parse the Markdown sources table into rows keyed by the File column."""
    headers: list[str] | None = None
    rows: dict[str, dict[str, str]] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not (line.startswith("|") and line.endswith("|")):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if _is_separator_row(cells):
            continue
        if headers is None:
            headers = cells
            continue
        if not any(cells):
            continue
        padded = cells + [""] * max(0, len(headers) - len(cells))
        row = {header: padded[index] for index, header in enumerate(headers)}
        file_key = row.get("File", "").strip()
        if file_key:
            if "Document" in row:
                row["Document"] = clean_document_title(row["Document"])
            rows[file_key] = row
    return rows


def _normalise_rel_path(relative_path: str) -> str:
    """Normalise a corpus-relative path to POSIX separators."""
    return PurePosixPath(relative_path.replace("\\", "/")).as_posix()


def is_corpus_file(relative_path: str) -> bool:
    """Return whether a corpus-relative path should be ingested."""
    path = PurePosixPath(_normalise_rel_path(relative_path))
    if path.name in _IGNORED_NAMES:
        return False
    return path.suffix.lower() in _CORPUS_EXTENSIONS


def filter_corpus_files(relative_paths: Iterable[str]) -> list[str]:
    """Keep ingestible corpus paths, normalised to POSIX and sorted."""
    candidates = {_normalise_rel_path(path) for path in relative_paths}
    return sorted(path for path in candidates if is_corpus_file(path))


def scan_corpus_files(corpus_dir: Path) -> list[Path]:
    """Return ingestible files under corpus_dir sorted by relative POSIX path."""
    root = Path(corpus_dir)
    if not root.is_dir():
        return []
    files = {path.relative_to(root).as_posix(): path for path in root.rglob("*") if path.is_file()}
    return [files[relative] for relative in filter_corpus_files(files)]


def load_sources(sources_path: Path) -> dict[str, dict[str, str]]:
    """Read and parse SOURCES.md, returning an empty mapping when it is absent."""
    if not sources_path.is_file():
        return {}
    return parse_sources_table(sources_path.read_text(encoding="utf-8"))


def find_registry_mismatches(
    corpus_files: Sequence[str], sources: Mapping[str, Mapping[str, str]]
) -> tuple[list[str], list[str]]:
    """Return (corpus files missing from SOURCES.md, SOURCES.md entries without a file)."""
    registered = {_normalise_rel_path(name) for name in sources}
    corpus_set = set(corpus_files)
    return sorted(corpus_set - registered), sorted(registered - corpus_set)


@dataclass
class FileOutcome:
    """Result of ingesting one corpus file."""

    rel_path: str
    status: str
    page_count: int | None
    chunk_count: int
    languages: list[str]
    elapsed_seconds: float
    error: str | None = None
    chunks_by_language: dict[str, int] = field(default_factory=dict)


@dataclass
class IngestSummary:
    """Aggregate numbers for one ingest run."""

    total_files: int
    ingested: int
    skipped: int
    failed: int
    total_chunks: int
    chunks_by_language: dict[str, int]
    files_by_group: dict[str, int]


def format_outcome(outcome: FileOutcome) -> str:
    """Format one per-file result as a single log line."""
    pages = "-" if outcome.page_count is None else str(outcome.page_count)
    languages = ",".join(outcome.languages) if outcome.languages else "-"
    line = (
        f"{outcome.rel_path}: status={outcome.status} pages={pages} "
        f"chunks={outcome.chunk_count} languages={languages} "
        f"elapsed={outcome.elapsed_seconds:.2f}s"
    )
    if outcome.error:
        line += f" error={outcome.error}"
    return line


def _document_details(
    session_factory: sessionmaker, document_id: UUID
) -> tuple[str, int | None, list[str], str | None, dict[str, int]]:
    """Load the stored state and per-language chunk counts for a document."""
    with session_factory() as session:
        document = session.get(Document, document_id)
        if document is None:
            return "failed", None, [], "document not found", {}
        rows = session.execute(
            select(Chunk.language, func.count(Chunk.id))
            .where(Chunk.document_id == document_id)
            .group_by(Chunk.language)
        ).all()
        chunks_by_language = {language: count for language, count in rows}
        languages = list(document.detected_languages or [])
        return (
            document.status,
            document.page_count,
            languages,
            document.error,
            chunks_by_language,
        )


def _build_outcome(
    session_factory: sessionmaker,
    rel_path: str,
    document_id: UUID,
    started: float,
    *,
    skipped: bool,
) -> FileOutcome:
    """Build a FileOutcome from the persisted document state."""
    status, page_count, languages, error, chunks_by_language = _document_details(
        session_factory, document_id
    )
    elapsed = time.perf_counter() - started
    chunk_count = sum(chunks_by_language.values())
    if skipped:
        return FileOutcome(
            rel_path=rel_path,
            status="skipped",
            page_count=page_count,
            chunk_count=chunk_count,
            languages=languages,
            elapsed_seconds=elapsed,
            error=None,
            chunks_by_language=chunks_by_language,
        )
    if status != "indexed":
        return FileOutcome(
            rel_path=rel_path,
            status="failed",
            page_count=page_count,
            chunk_count=chunk_count,
            languages=languages,
            elapsed_seconds=elapsed,
            error=error or f"document status: {status}",
            chunks_by_language=chunks_by_language,
        )
    return FileOutcome(
        rel_path=rel_path,
        status="indexed",
        page_count=page_count,
        chunk_count=chunk_count,
        languages=languages,
        elapsed_seconds=elapsed,
        error=None,
        chunks_by_language=chunks_by_language,
    )


async def _ingest_one(
    service: IngestionService,
    session_factory: sessionmaker,
    workspace_id: UUID,
    owner_id: UUID,
    rel_path: str,
    data: bytes,
    title: str | None = None,
) -> FileOutcome:
    """Register and process one file, returning its outcome without raising."""
    started = time.perf_counter()
    try:
        document, created = service.register_upload(
            workspace_id, owner_id, rel_path, data, title=title
        )
        if created:
            await service.process(document.id)
        elif document.status == "indexed":
            return _build_outcome(
                session_factory, rel_path, document.id, started, skipped=True
            )
        elif document.status == "failed":
            await service.retry(document.id)
        else:
            await service.process(document.id)
        return _build_outcome(session_factory, rel_path, document.id, started, skipped=False)
    except Exception as exc:
        return FileOutcome(
            rel_path=rel_path,
            status="failed",
            page_count=None,
            chunk_count=0,
            languages=[],
            elapsed_seconds=time.perf_counter() - started,
            error=f"{type(exc).__name__}: {exc}",
        )


def summarize_outcomes(
    outcomes: Sequence[FileOutcome], sources: Mapping[str, Mapping[str, str]]
) -> IngestSummary:
    """Aggregate per-file outcomes into run totals and breakdowns."""
    ingested = sum(1 for outcome in outcomes if outcome.status == "indexed")
    skipped = sum(1 for outcome in outcomes if outcome.status == "skipped")
    failed = sum(1 for outcome in outcomes if outcome.status == "failed")
    chunks_by_language: dict[str, int] = {}
    files_by_group: dict[str, int] = {}
    for outcome in outcomes:
        for language, count in outcome.chunks_by_language.items():
            chunks_by_language[language] = chunks_by_language.get(language, 0) + count
        group = str(sources.get(outcome.rel_path, {}).get("Group", "")).strip()
        group = group or "(unlisted)"
        if group.startswith("—") or group == "-":
            group = "(distractor)" if "distractor" in group else "(no group)"
        files_by_group[group] = files_by_group.get(group, 0) + 1
    return IngestSummary(
        total_files=len(outcomes),
        ingested=ingested,
        skipped=skipped,
        failed=failed,
        total_chunks=sum(outcome.chunk_count for outcome in outcomes),
        chunks_by_language=dict(sorted(chunks_by_language.items())),
        files_by_group=dict(sorted(files_by_group.items())),
    )


async def ingest_files(
    service: IngestionService,
    session_factory: sessionmaker,
    workspace_id: UUID,
    owner_id: UUID,
    files: Sequence[tuple[str, bytes]],
    *,
    concurrency: int = 2,
    sources: Mapping[str, Mapping[str, str]] | None = None,
    on_result: Callable[[FileOutcome], None] | None = None,
) -> IngestSummary:
    """Ingest (relative path, bytes) items with bounded concurrency and summarise results."""
    semaphore = asyncio.Semaphore(max(1, concurrency))
    source_map = sources or {}

    async def run_one(rel_path: str, data: bytes) -> FileOutcome:
        info = source_map.get(rel_path, {})
        title = clean_document_title(str(info.get("Document", ""))) or None
        async with semaphore:
            outcome = await _ingest_one(
                service, session_factory, workspace_id, owner_id, rel_path, data, title=title
            )
        if on_result is not None:
            on_result(outcome)
        return outcome

    outcomes = await asyncio.gather(
        *(run_one(rel_path, data) for rel_path, data in files)
    )
    return summarize_outcomes(list(outcomes), source_map)


def find_existing_status(
    session_factory: sessionmaker, workspace_id: UUID, digest: str
) -> str | None:
    """Return the status of a document with this file hash in the workspace, if any."""
    with session_factory() as session:
        return session.scalar(
            select(Document.status).where(
                Document.workspace_id == workspace_id,
                Document.file_hash == digest,
            )
        )


def get_or_create_workspace(
    session_factory: sessionmaker, name: str
) -> tuple[UUID, UUID, bool]:
    """Find or create a workspace owned by the development user.

    Returns (owner_id, workspace_id, created).
    """
    with session_factory() as session:
        user = get_or_create_dev_user(session)
        owner_id = user.id
        workspace = session.scalars(
            select(Workspace).where(
                Workspace.owner_id == owner_id,
                Workspace.name == name,
            )
        ).first()
        if workspace is not None:
            return owner_id, workspace.id, False
        workspace = Workspace(owner_id=owner_id, name=name)
        session.add(workspace)
        session.commit()
        session.refresh(workspace)
        return owner_id, workspace.id, True


def print_summary(summary: IngestSummary, embedder: Any | None = None) -> None:
    """Print the final ingest summary table."""
    print("=== Summary ===")
    print(f"Total files: {summary.total_files}")
    print(f"Ingested: {summary.ingested}")
    print(f"Skipped: {summary.skipped}")
    print(f"Failed: {summary.failed}")
    print(f"Total chunks: {summary.total_chunks}")
    language_parts = [
        f"{language}={count}" for language, count in sorted(summary.chunks_by_language.items())
    ]
    print(f"Chunks by language: {', '.join(language_parts) if language_parts else '-'}")
    group_parts = [
        f"{group}={count}" for group, count in sorted(summary.files_by_group.items())
    ]
    print(f"Files by group: {', '.join(group_parts) if group_parts else '-'}")
    if embedder is not None and hasattr(embedder, "hits") and hasattr(embedder, "misses"):
        print(f"Embedding cache: hits={embedder.hits} misses={embedder.misses}")


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the bulk-ingest CLI."""
    parser = argparse.ArgumentParser(
        description="Bulk-ingest a corpus directory into an Atlas workspace."
    )
    parser.add_argument(
        "--corpus",
        default=None,
        help="Corpus directory (default: ../../corpus relative to backend/)",
    )
    parser.add_argument(
        "--workspace-name",
        default="atlas-corpus",
        help="Target workspace name (reused when it already exists)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the ingest plan without computing embeddings",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        action="extend",
        default=None,
        metavar="FILE",
        help="Only ingest these corpus-relative files",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=2,
        help="Maximum number of files ingested concurrently",
    )
    parser.add_argument(
        "--contextual-headers",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Prepend document context headers to chunk text for embedding, lexical and "
        "rerank (default: CONTEXTUAL_HEADERS setting, on)",
    )
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse and validate CLI arguments."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.concurrency < 1:
        parser.error("--concurrency must be >= 1")
    return args


def default_corpus_dir() -> Path:
    """Return the repository corpus directory relative to this script."""
    return Path(__file__).resolve().parents[3] / "corpus"


async def run(args: argparse.Namespace) -> int:
    """Execute the bulk ingest and return the process exit code."""
    corpus_dir = Path(args.corpus).resolve() if args.corpus else default_corpus_dir()
    if not corpus_dir.is_dir():
        print(f"ERROR: corpus directory not found: {corpus_dir}")
        return 1

    session_factory = get_sessionmaker()
    user_id, workspace_id, created = get_or_create_workspace(
        session_factory, args.workspace_name
    )
    action = "created" if created else "existing"
    print(f"Workspace '{args.workspace_name}': {workspace_id} ({action})")

    sources = load_sources(corpus_dir / "SOURCES.md")
    if not sources:
        print("WARNING: SOURCES.md not found or contains no rows")

    corpus_paths = scan_corpus_files(corpus_dir)
    rel_paths = [path.relative_to(corpus_dir).as_posix() for path in corpus_paths]
    print(f"Scanning {corpus_dir}: {len(rel_paths)} file(s)")
    for rel_path in rel_paths:
        info = sources.get(rel_path)
        if info is None:
            print(f"  {rel_path}: UNREGISTERED")
        else:
            print(
                f"  {rel_path}: lang={info.get('Lang', '')} "
                f"group={info.get('Group', '')}"
            )

    unregistered, missing = find_registry_mismatches(rel_paths, sources)
    for rel_path in unregistered:
        print(f"WARNING: {rel_path} is present in corpus but missing from SOURCES.md")
    for rel_path in missing:
        print(f"WARNING: {rel_path} is listed in SOURCES.md but missing from corpus")

    selected = rel_paths
    if args.only:
        only = {_normalise_rel_path(path) for path in args.only}
        selected = [rel_path for rel_path in rel_paths if rel_path in only]
        for rel_path in sorted(only - set(rel_paths)):
            print(f"WARNING: --only file not found in corpus: {rel_path}")

    if args.dry_run:
        print("Dry run: no embeddings will be computed")
        for rel_path in selected:
            data = (corpus_dir / rel_path).read_bytes()
            digest = file_sha256(data)
            existing_status = find_existing_status(session_factory, workspace_id, digest)
            info = sources.get(rel_path, {})
            print(
                f"PLAN {rel_path} size={len(data)} "
                f"lang={info.get('Lang', '-')} group={info.get('Group', '-')} "
                f"existing={existing_status or 'new'}"
            )
        return 0

    items = [(rel_path, (corpus_dir / rel_path).read_bytes()) for rel_path in selected]
    service = get_ingestion_service()
    if args.contextual_headers is not None:
        service.contextual_headers = args.contextual_headers
    summary = await ingest_files(
        service,
        session_factory,
        workspace_id,
        user_id,
        items,
        concurrency=args.concurrency,
        sources=sources,
        on_result=lambda outcome: print(format_outcome(outcome), flush=True),
    )
    print_summary(summary, get_embedding())
    return 1 if summary.failed else 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for `python -m scripts.ingest_corpus`."""
    args = parse_args(argv)
    return asyncio.run(run(args))


if __name__ == "__main__":
    sys.exit(main())
