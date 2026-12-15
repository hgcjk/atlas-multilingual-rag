"""Command-line retrieval helper for manual verification.

Usage:
    python -m scripts.search_cli --workspace <uuid> "question" [--top-k 5]
    python -m scripts.search_cli  # lists the dev user's workspaces
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from collections.abc import Sequence
from uuid import UUID

from sqlalchemy import select

from app.api.deps import get_or_create_dev_user
from app.core.config import get_settings
from app.db.session import get_sessionmaker
from app.ingestion.tokenizer import load_tokenizer
from app.models.tables import Workspace
from app.providers.factory import get_embedding, get_llm, get_reranker
from app.retrieval.models import SearchOptions, SearchResult
from app.retrieval.retriever import Retriever
from app.vectorstore.qdrant_store import get_qdrant


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the search CLI."""
    parser = argparse.ArgumentParser(
        description="Run a hybrid search against an Atlas workspace."
    )
    parser.add_argument("--workspace", type=UUID, default=None, help="Workspace UUID to search")
    parser.add_argument("query", nargs="?", default=None, help="Question to search for")
    parser.add_argument("--top-k", type=int, default=5, help="Number of hits to return")
    parser.add_argument("--no-rerank", action="store_true", help="Disable reranking")
    parser.add_argument("--no-translate", action="store_true", help="Disable query translation")
    parser.add_argument("--no-dense", action="store_true", help="Disable the dense channel")
    parser.add_argument("--no-lexical", action="store_true", help="Disable the lexical channel")
    parser.add_argument(
        "--lang",
        dest="languages",
        action="append",
        default=None,
        help="Restrict retrieval to a document language (repeatable)",
    )
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse and validate CLI arguments."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.workspace is not None:
        if args.query is None or not args.query.strip():
            parser.error("a query is required when --workspace is specified")
        args.query = args.query.strip()
    return args


def build_options(args: argparse.Namespace) -> SearchOptions:
    """Translate parsed CLI flags into retrieval options."""
    return SearchOptions(
        top_k=args.top_k,
        candidate_k=max(30, args.top_k),
        use_dense=not args.no_dense,
        use_lexical=not args.no_lexical,
        translate_query=not args.no_translate,
        rerank=not args.no_rerank,
        languages=args.languages,
    )


def build_retriever() -> Retriever:
    """Build a retriever with the same dependencies as the API."""
    return Retriever(
        session_factory=get_sessionmaker(),
        qdrant=get_qdrant(),
        embedder=get_embedding(),
        llm=get_llm(),
        reranker=get_reranker(),
        tokenizer=load_tokenizer(),
        settings=get_settings(),
    )


def list_workspaces() -> None:
    """Print all workspaces owned by the development user."""
    with get_sessionmaker()() as session:
        user = get_or_create_dev_user(session)
        workspaces = list(
            session.scalars(
                select(Workspace)
                .where(Workspace.owner_id == user.id)
                .order_by(Workspace.created_at.asc())
            ).all()
        )
    if not workspaces:
        print("No workspaces found for the development user.")
        return
    for workspace in workspaces:
        print(f"{workspace.id}  {workspace.name}")


def print_result(result: SearchResult, elapsed_ms: float) -> None:
    """Print search diagnostics and hits in a human-readable form."""
    debug = result.debug
    print(f"Query language: {debug.query_language}")
    print(f"Target languages: {', '.join(debug.target_languages) or '-'}")
    if debug.translations:
        for language, translation in debug.translations.items():
            print(f"Translation [{language}]: {translation}")
    else:
        print("Translations: none")
    timings = ", ".join(f"{name}={value:.1f}" for name, value in debug.timings_ms.items())
    print(f"Timings (ms): {timings}")
    warnings = "; ".join(debug.warnings) if debug.warnings else "none"
    print(f"Warnings: {warnings}")
    print(f"Hits: {len(result.hits)} (wall {elapsed_ms:.1f} ms)")
    for rank, hit in enumerate(result.hits, start=1):
        preview = " ".join(hit.content.split())[:120]
        print(
            f"{rank}. score={hit.score:.4f} dense_rank={hit.dense_rank} "
            f"lexical_rank={hit.lexical_rank} lang={hit.language} "
            f"{hit.filename}:{hit.page_number} | {preview}"
        )


async def run_search(args: argparse.Namespace) -> None:
    """Run a single search and print the result."""
    retriever = build_retriever()
    started = time.perf_counter()
    result = await retriever.search(args.workspace, args.query, build_options(args))
    elapsed_ms = (time.perf_counter() - started) * 1000
    print_result(result, elapsed_ms)


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point for `python -m scripts.search_cli`."""
    args = parse_args(argv)
    if args.workspace is None:
        list_workspaces()
        return
    asyncio.run(run_search(args))


if __name__ == "__main__":
    sys.exit(main())
