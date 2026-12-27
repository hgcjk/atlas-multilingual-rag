"""Run Atlas evaluation experiments and write records, summary, report and charts.

Usage (from backend/):
    python -m scripts.run_eval --dataset ../../evaluation/datasets/atlas_v1.jsonl
        [--workspace-name atlas-corpus] [--experiments A_dense_only,E_full]
        [--modes retrieval,matrix,answers] [--limit N] [--label v1]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import sessionmaker

from app.api.deps import get_answer_service, get_retriever
from app.core.config import get_settings
from app.db.session import get_sessionmaker
from app.evaluation.dataset import EvalCase, load_dataset
from app.evaluation.report import (
    chart_experiments,
    chart_latency,
    chart_matrix,
    render_markdown,
)
from app.evaluation.runner import (
    aggregate,
    load_experiments,
    run_answers,
    run_matrix,
    run_retrieval,
)
from app.ingestion.tokenizer import load_tokenizer
from app.models.tables import Chunk, User, Workspace
from app.retrieval.models import SearchOptions

_VALID_MODES = ("retrieval", "matrix", "answers")


def _progress_printer(stage: str) -> Callable[[int, int], None]:
    """Build a progress callback printing every 10 cases and at completion."""

    def callback(done: int, total: int) -> None:
        if total <= 0:
            return
        if done % 10 == 0 or done == total:
            print(f"[{stage}] {done}/{total} cases", flush=True)

    return callback


def _split_csv(value: str) -> list[str]:
    """Split a comma-separated CLI argument into trimmed non-empty items."""
    return [part.strip() for part in value.split(",") if part.strip()]


def parse_experiment_selection(value: str | None) -> list[str] | None:
    """Parse the --experiments option into an ordered name list."""
    if value is None:
        return None
    names = _split_csv(value)
    if not names:
        raise ValueError("--experiments must list at least one experiment name")
    deduplicated: list[str] = []
    for name in names:
        if name not in deduplicated:
            deduplicated.append(name)
    return deduplicated


def load_pricing(path: Path) -> dict[str, Any]:
    """Load pricing.json, returning an empty mapping when the file is absent."""
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: pricing config must be a JSON object")
    return payload


def get_git_commit(cwd: Path | None = None) -> str | None:
    """Return the short git commit hash, or None when git is unavailable."""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    commit = completed.stdout.strip()
    return commit or None


def write_jsonl(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    """Write records as UTF-8 JSON Lines."""
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def degraded_cases(records: Sequence[Mapping[str, Any]]) -> list[str]:
    """Describe records where a call failed or the pipeline silently fell back.

    Retrieval degrades gracefully (e.g. no reranking when the account is out of credit), which is
    right for users but would make an evaluation look valid when it is not.
    """
    found = []
    for record in records:
        problems = [str(record["error"])] if record.get("error") else []
        problems += [w for w in record.get("warnings") or [] if "failed" in str(w)]
        if problems:
            found.append(f"{record.get('case_id')} ({record.get('experiment')}): {problems[0]}")
    return found


def build_parser() -> argparse.ArgumentParser:
    """Build the evaluation CLI parser."""
    parser = argparse.ArgumentParser(
        description="Run Atlas retrieval, language-matrix and answer evaluations."
    )
    parser.add_argument(
        "--dataset",
        default="../../evaluation/datasets/atlas_v1.jsonl",
        help="Path to the JSONL evaluation dataset",
    )
    parser.add_argument("--workspace-name", default="atlas-corpus")
    parser.add_argument(
        "--experiments",
        default=None,
        help="Comma-separated experiment names (default: all configured experiments)",
    )
    parser.add_argument(
        "--modes",
        default="retrieval,matrix,answers",
        help="Comma-separated subset of retrieval,matrix,answers",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--label", default="v1")
    parser.add_argument(
        "--config",
        default="../../evaluation/configs/experiments.json",
        help="Path to experiments.json",
    )
    parser.add_argument(
        "--pricing",
        default="../../evaluation/configs/pricing.json",
        help="Path to pricing.json",
    )
    parser.add_argument(
        "--results-dir",
        default="../../evaluation/results",
        help="Directory where timestamped result folders are created",
    )
    parser.add_argument(
        "--fail-on-degraded",
        action="store_true",
        help="Exit with 1 when a call failed or fell back (results are still written)",
    )
    parser.add_argument(
        "--warm-cache",
        action="store_true",
        help="Keep retriever caches warm across experiments (disables cold runs)",
    )
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse and validate CLI arguments."""
    parser = build_parser()
    args = parser.parse_args(argv)
    modes = _split_csv(args.modes)
    if not modes:
        parser.error("--modes must select at least one of retrieval,matrix,answers")
    unknown_modes = [mode for mode in modes if mode not in _VALID_MODES]
    if unknown_modes:
        parser.error(
            f"unknown mode(s): {', '.join(unknown_modes)}; "
            f"valid modes: {', '.join(_VALID_MODES)}"
        )
    args.mode_list = modes
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be >= 1")
    return args


def _select_experiments(
    requested: list[str] | None,
    available: Mapping[str, SearchOptions],
) -> dict[str, SearchOptions]:
    """Select requested experiments preserving CLI order."""
    if requested is None:
        return dict(available)
    unknown = [name for name in requested if name not in available]
    if unknown:
        raise ValueError(
            f"unknown experiment(s): {', '.join(unknown)}; "
            f"available: {', '.join(available)}"
        )
    return {name: available[name] for name in requested}


def _workspace_chunk_count(session_factory: sessionmaker, workspace_id: UUID) -> int:
    """Count indexed chunks in the evaluation workspace."""
    with session_factory() as session:
        count = session.scalar(
            select(func.count(Chunk.id)).where(Chunk.workspace_id == workspace_id)
        )
    return int(count or 0)


def find_indexed_workspace(session_factory: sessionmaker, name: str) -> UUID:
    """Return the knowledge base called ``name``, whoever owns it.

    ``give_workspaces`` moves the ingested knowledge bases from dev@local to a real account, so the
    owner cannot be assumed. Never creates one: evaluating an empty knowledge base only produces
    zeros that look like results. With several of the same name, the one with most chunks is used.
    """
    chunk_count = func.count(Chunk.id)
    with session_factory() as session:
        rows = session.execute(
            select(Workspace.id, Workspace.name, User.email, chunk_count)
            .join(User, Workspace.owner_id == User.id)
            .outerjoin(Chunk, Chunk.workspace_id == Workspace.id)
            .group_by(Workspace.id, Workspace.name, User.email)
            .order_by(chunk_count.desc())
        ).all()
    for workspace_id, workspace_name, _, chunks in rows:
        if workspace_name == name and chunks:
            return workspace_id
    available = ", ".join(f"{n!r} ({chunks} chunks)" for _, n, _, chunks in rows) or "none"
    raise ValueError(
        f"no indexed knowledge base named {name!r}; found: {available}. Nothing was evaluated."
    )


def _workspace_header_count(session_factory: sessionmaker, workspace_id: UUID) -> int:
    """Count chunks indexed with a contextual header (the index itself, not the setting)."""
    with session_factory() as session:
        count = session.scalar(
            select(func.count(Chunk.id)).where(
                Chunk.workspace_id == workspace_id, Chunk.context_header.is_not(None)
            )
        )
    return int(count or 0)


async def run(args: argparse.Namespace) -> int:
    """Execute the selected evaluation modes and write result artifacts."""
    started_at = datetime.now()
    modes: list[str] = list(getattr(args, "mode_list", _split_csv(args.modes)))
    dataset_path = Path(args.dataset)
    if not dataset_path.is_file():
        print(f"ERROR: dataset file not found: {dataset_path}")
        return 1

    config_path = Path(args.config)
    if not config_path.is_file():
        print(f"ERROR: experiments config not found: {config_path}")
        return 1
    try:
        _, available_experiments, configured_matrix, answer_experiment = (
            load_experiments(config_path)
        )
        selected_experiments = _select_experiments(
            parse_experiment_selection(args.experiments),
            available_experiments,
        )
        cases: list[EvalCase] = load_dataset(dataset_path)
        pricing = load_pricing(Path(args.pricing))
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}")
        return 1

    if args.limit is not None:
        cases = cases[: args.limit]
    if not cases:
        print("WARNING: evaluation dataset contains no cases")

    selected_names = list(selected_experiments)
    matrix_names = [
        name for name in configured_matrix if name in selected_experiments
    ]
    matrix_experiments = {
        name: selected_experiments[name] for name in matrix_names
    }
    if answer_experiment in selected_experiments:
        selected_answer_experiment = answer_experiment
    elif "E_full" in selected_experiments:
        selected_answer_experiment = "E_full"
    else:
        selected_answer_experiment = selected_names[0]
    if "answers" in modes and selected_answer_experiment != answer_experiment:
        print(
            f"WARNING: configured answer experiment {answer_experiment!r} is not "
            f"selected; using {selected_answer_experiment!r}"
        )

    settings = get_settings()
    session_factory = get_sessionmaker()
    try:
        workspace_id = find_indexed_workspace(session_factory, args.workspace_name)
    except ValueError as exc:
        print(f"ERROR: {exc}")
        return 1
    chunk_count = _workspace_chunk_count(session_factory, workspace_id)
    header_count = _workspace_header_count(session_factory, workspace_id)
    print(
        f"Workspace {args.workspace_name!r} ({workspace_id}): "
        f"{chunk_count} chunk(s), {header_count} with header, "
        f"{len(cases)} case(s), modes={','.join(modes)}"
    )

    if settings.contextual_headers != (header_count == chunk_count):
        print(
            f"WARNING: CONTEXTUAL_HEADERS={settings.contextual_headers}, but {header_count} of "
            f"{chunk_count} chunks were indexed with a header"
        )

    tokenizer = None
    try:
        tokenizer = load_tokenizer(settings.tokenizer_path)
    except Exception as exc:
        print(
            f"WARNING: tokenizer unavailable ({type(exc).__name__}: {exc}); "
            "token counts will be zero"
        )

    records_retrieval: list[dict[str, Any]] = []
    records_matrix: list[dict[str, Any]] = []
    records_answers: list[dict[str, Any]] = []
    cold_cache = not bool(getattr(args, "warm_cache", False))

    if "retrieval" in modes:
        retriever = get_retriever()
        records_retrieval = await run_retrieval(
            retriever,
            workspace_id,
            cases,
            selected_experiments,
            tokenizer=tokenizer,
            progress=_progress_printer("retrieval"),
            cold_cache=cold_cache,
        )
    if "matrix" in modes:
        if not matrix_experiments:
            print("WARNING: no configured matrix experiment is selected")
        else:
            retriever = get_retriever()
            records_matrix = await run_matrix(
                retriever,
                workspace_id,
                cases,
                matrix_experiments,
                tokenizer=tokenizer,
                progress=_progress_printer("matrix"),
                cold_cache=cold_cache,
            )
    if "answers" in modes:
        answer_service = get_answer_service()
        records_answers = await run_answers(
            answer_service,
            workspace_id,
            cases,
            selected_experiments[selected_answer_experiment],
            tokenizer=tokenizer,
            experiment=selected_answer_experiment,
            progress=_progress_printer("answers"),
        )

    worst_experiment = (
        "E_full" if "E_full" in selected_experiments else selected_answer_experiment
    )
    summary = aggregate(
        {
            "retrieval": records_retrieval,
            "matrix": records_matrix,
            "answers": records_answers,
        },
        pricing=pricing,
        worst_experiment=worst_experiment,
    )
    summary["counts"]["cases"] = len(cases)

    timestamp_folder = started_at.strftime("%Y%m%d_%H%M%S")
    timestamp_iso = started_at.isoformat(timespec="seconds")
    run_id = f"{timestamp_folder}_{args.label}"
    result_dir = Path(args.results_dir) / run_id
    result_dir.mkdir(parents=True, exist_ok=True)

    backend_dir = Path(__file__).resolve().parents[1]
    git_commit = get_git_commit(backend_dir)
    models = {
        "llm": settings.llm_model,
        "embedding": settings.embedding_model,
        "reranker": settings.reranker_model,
        "provider_mode": settings.provider_mode,
    }
    meta: dict[str, Any] = {
        "timestamp": timestamp_iso,
        "git_commit": git_commit,
        "label": args.label,
        "dataset": str(dataset_path),
        "workspace_name": args.workspace_name,
        "workspace_id": str(workspace_id),
        "chunk_count": chunk_count,
        "case_count": len(cases),
        "modes": modes,
        "experiments": selected_names,
        "matrix_experiments": matrix_names,
        "answer_experiment": selected_answer_experiment,
        "cold_cache": cold_cache,
        "models": models,
    }
    config_payload = {
        "run_id": run_id,
        "timestamp": timestamp_iso,
        "label": args.label,
        "dataset": str(dataset_path),
        "workspace_name": args.workspace_name,
        "workspace_id": str(workspace_id),
        "chunk_count": chunk_count,
        "case_count": len(cases),
        "limit": args.limit,
        "modes": modes,
        "experiments": {
            name: options.model_dump()
            for name, options in selected_experiments.items()
        },
        "matrix_experiments": matrix_names,
        "answer_experiment": selected_answer_experiment,
        "cold_cache": cold_cache,
        "models": models,
        "index_settings": {
            "contextual_headers_setting": settings.contextual_headers,
            "chunks_with_header": header_count,
            "embedding_dim": settings.embedding_dim,
            "embedding_query_instruction": settings.embedding_query_instruction,
            "min_evidence_score": settings.min_evidence_score,
            "max_context_chunks": settings.max_context_chunks,
        },
        "git_commit": git_commit,
        "pricing": pricing,
    }

    (result_dir / "config.json").write_text(
        json.dumps(config_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_jsonl(result_dir / "records_retrieval.jsonl", records_retrieval)
    write_jsonl(result_dir / "records_matrix.jsonl", records_matrix)
    write_jsonl(result_dir / "records_answers.jsonl", records_answers)
    (result_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    report_text = render_markdown(summary, meta)
    (result_dir / "report.md").write_text(report_text, encoding="utf-8")
    (result_dir / "chart_experiments.png").write_bytes(chart_experiments(summary))
    (result_dir / "chart_latency.png").write_bytes(chart_latency(summary))
    if "matrix" in modes:
        for name in matrix_names:
            (result_dir / f"chart_matrix_{name}.png").write_bytes(
                chart_matrix(summary, name)
            )

    print(f"\nResults written to: {result_dir.resolve()}")
    print(report_text)
    degraded = degraded_cases([*records_retrieval, *records_matrix, *records_answers])
    if degraded:
        print(f"WARNING: {len(degraded)} record(s) with a failed or skipped step, for example:")
        for line in degraded[:5]:
            print(f"  {line}")
        if getattr(args, "fail_on_degraded", False):
            return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for `python -m scripts.run_eval`."""
    args = parse_args(argv)
    return asyncio.run(run(args))


if __name__ == "__main__":
    sys.exit(main())
