"""Offline evaluation runner: experiments, retrieval/matrix/answer runs and aggregation."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol
from uuid import UUID

from pydantic import ValidationError
from tokenizers import Tokenizer

from app.evaluation.dataset import EvalCase, Evidence, evidence_languages
from app.evaluation.matching import chunk_matches_evidence, relevance_labels
from app.evaluation.metrics import (
    bootstrap_ci,
    evidence_recall_at_k,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
    refusal_confusion,
)
from app.generation.models import AnswerResult
from app.ingestion.tokenizer import count_tokens
from app.retrieval.models import SearchOptions, SearchResult

_METRIC_KEYS = (
    "recall@1",
    "recall@3",
    "recall@5",
    "recall@10",
    "mrr@10",
    "ndcg@10",
    "evidence_recall@5",
)
_USAGE_KEYS = (
    "embedding_calls",
    "translation_calls",
    "rerank_calls",
    "answer_calls",
    "query_tokens",
    "document_tokens",
    "embedding_tokens",
    "rerank_tokens",
    "llm_input_tokens",
    "llm_output_tokens",
)
_PRICE_KEYS = ("embedding", "rerank", "llm_input", "llm_output")
_TOKENS_PER_MILLION = 1_000_000.0


class RetrieverLike(Protocol):
    """Minimal retriever interface used by the evaluation runner."""

    async def search(
        self,
        workspace_id: UUID,
        query: str,
        options: SearchOptions | None = None,
    ) -> SearchResult: ...


class AnswerServiceLike(Protocol):
    """Minimal answer service interface used by the evaluation runner."""

    async def answer(
        self,
        workspace_id: UUID,
        question: str,
        answer_language: str | None = None,
        options: SearchOptions | None = None,
    ) -> AnswerResult: ...


class ReadablePathLike(Protocol):
    """Object exposing read_text for dependency-injected config paths."""

    def read_text(self, encoding: str = "utf-8") -> str: ...


def _format_validation_error(exc: ValidationError) -> str:
    """Format a pydantic validation error as one readable line."""
    parts: list[str] = []
    for error in exc.errors():
        location = ".".join(str(part) for part in error.get("loc", ())) or "<root>"
        message = str(error.get("msg", "invalid value"))
        parts.append(f"{location}: {message}")
    return "; ".join(parts)


def _validate_option_fields(label: str, values: Mapping[str, Any]) -> None:
    """Reject unknown SearchOptions fields with a clear error message."""
    unknown = sorted(
        str(key) for key in values if key not in SearchOptions.model_fields
    )
    if unknown:
        raise ValueError(
            f"{label}: unknown SearchOptions field(s): {', '.join(unknown)}"
        )


def parse_experiments(
    config: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, SearchOptions], list[str], str]:
    """Build experiment SearchOptions from an already-parsed config mapping.

    Returns ``(base_options, experiments, matrix_experiments, answer_experiment)``.
    """
    if not isinstance(config, Mapping):
        raise ValueError("experiments config must be an object")

    raw_base = config.get("base", {})
    if raw_base is None:
        raw_base = {}
    if not isinstance(raw_base, Mapping):
        raise ValueError("'base' must be an object")
    base_options = dict(raw_base)
    _validate_option_fields("base", base_options)
    try:
        SearchOptions.model_validate(base_options)
    except ValidationError as exc:
        raise ValueError(
            f"invalid base options: {_format_validation_error(exc)}"
        ) from exc

    raw_experiments = config.get("experiments")
    if not isinstance(raw_experiments, Mapping) or not raw_experiments:
        raise ValueError("'experiments' must be a non-empty object")
    experiments: dict[str, SearchOptions] = {}
    for raw_name, raw_override in raw_experiments.items():
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError("experiment names must be non-empty strings")
        name = raw_name.strip()
        if not isinstance(raw_override, Mapping):
            raise ValueError(f"experiment {name!r} must be an object")
        override = dict(raw_override)
        _validate_option_fields(f"experiment {name!r}", override)
        merged = {**base_options, **override}
        try:
            experiments[name] = SearchOptions.model_validate(merged)
        except ValidationError as exc:
            raise ValueError(
                f"experiment {name!r}: invalid SearchOptions: "
                f"{_format_validation_error(exc)}"
            ) from exc

    raw_matrix = config.get("matrix_experiments", [])
    if raw_matrix is None:
        raw_matrix = []
    if not isinstance(raw_matrix, list) or not all(
        isinstance(item, str) for item in raw_matrix
    ):
        raise ValueError("'matrix_experiments' must be a list of experiment names")
    matrix_experiments = [item.strip() for item in raw_matrix if item.strip()]
    for name in matrix_experiments:
        if name not in experiments:
            raise ValueError(
                f"matrix experiment {name!r} is not defined in experiments"
            )

    raw_answer = config.get("answer_experiment", "")
    if raw_answer is None:
        raw_answer = ""
    if not isinstance(raw_answer, str):
        raise ValueError("'answer_experiment' must be a string")
    answer_experiment = raw_answer.strip()
    if answer_experiment and answer_experiment not in experiments:
        raise ValueError(
            f"answer experiment {answer_experiment!r} is not defined in experiments"
        )

    return base_options, experiments, matrix_experiments, answer_experiment


def load_experiments(
    path: str | Path | ReadablePathLike,
) -> tuple[dict[str, Any], dict[str, SearchOptions], list[str], str]:
    """Load and validate an experiments JSON config file."""
    source = path if hasattr(path, "read_text") else Path(path)
    text = source.read_text(encoding="utf-8")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid JSON: {exc.msg}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: config must be a JSON object")
    return parse_experiments(payload)


def _count_text_tokens(tokenizer: Tokenizer | None, text: str) -> int:
    """Count tokens with the given tokenizer, returning 0 when unavailable."""
    if tokenizer is None or not text:
        return 0
    return count_tokens(tokenizer, text)


def _empty_usage(**overrides: int) -> dict[str, int]:
    """Return a zeroed usage mapping with optional overrides."""
    usage = {key: 0 for key in _USAGE_KEYS}
    usage.update(overrides)
    return usage


def _retrieval_usage(
    options: SearchOptions,
    result: SearchResult,
    question: str,
    tokenizer: Tokenizer | None,
) -> dict[str, int]:
    """Estimate provider call counts and token usage for one search."""
    query_tokens = _count_text_tokens(tokenizer, question)
    embedding_calls = 1 if options.use_dense else 0
    target_languages = result.debug.target_languages
    query_language = result.debug.query_language
    translate_requested = (
        options.use_lexical
        and options.translate_query
        and any(language != query_language for language in target_languages)
    )
    translation_calls = 1 if translate_requested else 0
    rerank_calls = 1 if options.rerank and result.hits else 0
    # The reranker receives every fused candidate (up to candidate_k), not just the top_k hits
    # we get back, and the API bills query tokens once per document. Candidate texts are not
    # returned, so scale the average returned-hit length up to candidate_k.
    returned_tokens = (
        sum(_count_text_tokens(tokenizer, hit.content) for hit in result.hits)
        if rerank_calls
        else 0
    )
    n_candidates = max(options.candidate_k, len(result.hits)) if rerank_calls else 0
    rerank_document_tokens = (
        round(returned_tokens / len(result.hits) * n_candidates) if rerank_calls else 0
    )
    translation_output_tokens = (
        sum(
            _count_text_tokens(tokenizer, text)
            for text in result.debug.translations.values()
        )
        if translation_calls
        else 0
    )
    return _empty_usage(
        embedding_calls=embedding_calls,
        translation_calls=translation_calls,
        rerank_calls=rerank_calls,
        query_tokens=query_tokens,
        document_tokens=rerank_document_tokens,
        embedding_tokens=query_tokens * embedding_calls,
        rerank_tokens=query_tokens * n_candidates + rerank_document_tokens,
        llm_input_tokens=query_tokens * translation_calls,
        llm_output_tokens=translation_output_tokens,
    )


def _sum_usage(*usages: Mapping[str, int]) -> dict[str, int]:
    """Add usage mappings key by key."""
    return {key: sum(int(u.get(key, 0)) for u in usages) for key in _USAGE_KEYS}


def _answer_usage(
    question: str,
    result: AnswerResult,
    llm_called: bool,
    tokenizer: Tokenizer | None,
) -> dict[str, int]:
    """Estimate provider call counts and token usage for one answer."""
    if not llm_called:
        return _empty_usage()
    query_tokens = _count_text_tokens(tokenizer, question)
    context_tokens = sum(
        _count_text_tokens(tokenizer, hit.content)
        for hit in result.search.hits[:6]
    )
    output_tokens = _count_text_tokens(tokenizer, result.answer)
    return _empty_usage(
        answer_calls=1,
        query_tokens=query_tokens,
        document_tokens=context_tokens,
        llm_input_tokens=query_tokens + context_tokens,
        llm_output_tokens=output_tokens,
    )


def _file_language(filename: str) -> str | None:
    """Return the language directory (first path segment) of a corpus file."""
    normalized = filename.replace("\\", "/")
    parts = normalized.split("/")
    if len(parts) >= 2 and parts[0]:
        return parts[0]
    return None


def _score_hits(
    hits: Sequence[Any],
    evidence: Sequence[Evidence],
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Label hits against gold evidence and compute retrieval metrics."""
    pairs = [(hit.filename, hit.content) for hit in hits]
    labels = relevance_labels(pairs, list(evidence))
    n_relevant = len(evidence)
    metrics = {
        "recall@1": recall_at_k(labels, n_relevant, 1),
        "recall@3": recall_at_k(labels, n_relevant, 3),
        "recall@5": recall_at_k(labels, n_relevant, 5),
        "recall@10": recall_at_k(labels, n_relevant, 10),
        "mrr@10": mrr_at_k(labels, 10),
        "ndcg@10": ndcg_at_k(labels, 10, n_relevant=n_relevant),
        "evidence_recall@5": evidence_recall_at_k(pairs, list(evidence), 5),
    }
    hit_records = [
        {
            "filename": hit.filename,
            "page": hit.page_number,
            "language": hit.language,
            "relevant": bool(label),
        }
        for hit, label in zip(hits, labels, strict=True)
    ]
    return hit_records, metrics


def _error_metrics() -> dict[str, None]:
    """Return None placeholders for metric fields on failed records."""
    return {key: None for key in _METRIC_KEYS}


def _clear_retriever_caches(retriever: RetrieverLike) -> None:
    """Clear retriever caches when the retriever exposes ``clear_caches``."""
    clear_caches = getattr(retriever, "clear_caches", None)
    if callable(clear_caches):
        clear_caches()


async def run_retrieval(
    retriever: RetrieverLike,
    workspace_id: UUID,
    cases: Sequence[EvalCase],
    experiments: Mapping[str, SearchOptions],
    *,
    tokenizer: Tokenizer | None = None,
    progress: Callable[[int, int], None] | None = None,
    cold_cache: bool = True,
) -> list[dict[str, Any]]:
    """Run every experiment on every answerable case and record metrics.

    When ``cold_cache`` is true, retriever caches are cleared before each
    experiment so latency measurements are not shared across experiments.
    """
    answerable_cases = [case for case in cases if case.answerable]
    records: list[dict[str, Any]] = []
    for experiment_name, options in experiments.items():
        if cold_cache:
            _clear_retriever_caches(retriever)
        for case_index, case in enumerate(answerable_cases, start=1):
            languages = sorted(evidence_languages(case))
            evidence_language_set = {language.lower() for language in languages}
            cross_lingual = (
                case.question_language.lower() not in evidence_language_set
            )
            base: dict[str, Any] = {
                "case_id": case.id,
                "item_id": case.item_id,
                "question": case.question,
                "question_language": case.question_language,
                "evidence_languages": languages,
                "cross_lingual": cross_lingual,
                "expected_files": sorted({item.file for item in case.evidence}),
            }
            try:
                result = await retriever.search(workspace_id, case.question, options)
            except Exception as exc:
                records.append(
                    {
                        **base,
                        "experiment": experiment_name,
                        "hits": [],
                        **_error_metrics(),
                        "timings_ms": {},
                        "warnings": [],
                        "translations": {},
                        "usage": _empty_usage(),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
            else:
                hit_records, metrics = _score_hits(result.hits, case.evidence)
                records.append(
                    {
                        **base,
                        "experiment": experiment_name,
                        "hits": hit_records,
                        **metrics,
                        "timings_ms": dict(result.debug.timings_ms),
                        "warnings": list(result.debug.warnings),
                        "translations": dict(result.debug.translations),
                        "usage": _retrieval_usage(
                            options, result, case.question, tokenizer
                        ),
                    }
                )
            if progress is not None:
                progress(case_index, len(answerable_cases))
    return records


async def run_matrix(
    retriever: RetrieverLike,
    workspace_id: UUID,
    cases: Sequence[EvalCase],
    experiments: Mapping[str, SearchOptions],
    *,
    tokenizer: Tokenizer | None = None,
    progress: Callable[[int, int], None] | None = None,
    cold_cache: bool = True,
) -> list[dict[str, Any]]:
    """Run per-document-language searches on parallel-group answerable cases.

    When ``cold_cache`` is true, retriever caches are cleared before each
    experiment so latency measurements are not shared across experiments.
    """
    eligible_cases = [
        case for case in cases if case.answerable and case.parallel_group
    ]
    records: list[dict[str, Any]] = []
    for experiment_name, base_options in experiments.items():
        if cold_cache:
            _clear_retriever_caches(retriever)
        for case_index, case in enumerate(eligible_cases, start=1):
            languages = sorted(evidence_languages(case))
            for doc_language in languages:
                language_evidence = [
                    item
                    for item in case.evidence
                    if _file_language(item.file) == doc_language
                ]
                if not language_evidence:
                    continue
                options = base_options.model_copy(
                    update={"languages": [doc_language]}
                )
                base: dict[str, Any] = {
                    "case_id": case.id,
                    "item_id": case.item_id,
                    "question": case.question,
                    "question_language": case.question_language,
                    "parallel_group": case.parallel_group,
                    "experiment": experiment_name,
                    "doc_language": doc_language,
                }
                try:
                    result = await retriever.search(
                        workspace_id, case.question, options
                    )
                except Exception as exc:
                    records.append(
                        {
                            **base,
                            "hits": [],
                            **_error_metrics(),
                            "timings_ms": {},
                            "warnings": [],
                            "translations": {},
                            "usage": _empty_usage(),
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                else:
                    hit_records, metrics = _score_hits(
                        result.hits, language_evidence
                    )
                    records.append(
                        {
                            **base,
                            "hits": hit_records,
                            **metrics,
                            "timings_ms": dict(result.debug.timings_ms),
                            "warnings": list(result.debug.warnings),
                            "translations": dict(result.debug.translations),
                            "usage": _retrieval_usage(
                                options, result, case.question, tokenizer
                            ),
                        }
                    )
            if progress is not None:
                progress(case_index, len(eligible_cases))
    return records


def _citation_accuracy(
    case: EvalCase,
    citations: Sequence[Any],
    content_by_chunk: Mapping[str, str],
) -> float | None:
    """Return the fraction of citations matching any gold evidence item."""
    if not case.answerable or not citations:
        return None
    matched = 0
    for citation in citations:
        content = content_by_chunk.get(
            str(citation.chunk_id), citation.snippet
        )
        if any(
            chunk_matches_evidence(citation.filename, content, item)
            for item in case.evidence
        ):
            matched += 1
    return matched / len(citations)


def _answer_llm_called(result: AnswerResult) -> bool:
    """Return whether answering reached the generation LLM call."""
    if result.answered:
        return True
    return result.refusal_reason == "model_declined"


async def run_answers(
    answer_service: AnswerServiceLike,
    workspace_id: UUID,
    cases: Sequence[EvalCase],
    options: SearchOptions | None,
    *,
    tokenizer: Tokenizer | None = None,
    experiment: str | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> list[dict[str, Any]]:
    """Run answer generation on every case, including unanswerable ones."""
    records: list[dict[str, Any]] = []
    total_cases = len(cases)
    for case_index, case in enumerate(cases, start=1):
        base: dict[str, Any] = {
            "case_id": case.id,
            "item_id": case.item_id,
            "question": case.question,
            "question_language": case.question_language,
            "answerable": case.answerable,
            "experiment": experiment,
        }
        try:
            result = await answer_service.answer(
                workspace_id,
                case.question,
                answer_language=case.question_language,
                options=options,
            )
        except Exception as exc:
            records.append(
                {
                    **base,
                    "answered": None,
                    "refusal_reason": None,
                    "answer": None,
                    "answer_language": None,
                    "citations": [],
                    "citation_accuracy": None,
                    "timings_ms": {},
                    "warnings": [],
                    "usage": _empty_usage(),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            if progress is not None:
                progress(case_index, total_cases)
            continue
        content_by_chunk = {
            str(hit.chunk_id): hit.content for hit in result.search.hits
        }
        citations_payload = [
            citation.model_dump(mode="json") for citation in result.citations
        ]
        llm_called = _answer_llm_called(result)
        records.append(
            {
                **base,
                "answered": result.answered,
                "refusal_reason": result.refusal_reason,
                "answer": result.answer,
                "answer_language": result.answer_language,
                "citations": citations_payload,
                "citation_accuracy": _citation_accuracy(
                    case, result.citations, content_by_chunk
                ),
                "timings_ms": dict(result.timings_ms),
                "warnings": list(result.search.debug.warnings),
                # The answer service retrieves first, so its embedding / translation /
                # rerank usage is counted too (it was missing from answer-only reports).
                "usage": _sum_usage(
                    _retrieval_usage(
                        options or SearchOptions(), result.search, case.question, tokenizer
                    ),
                    _answer_usage(case.question, result, llm_called, tokenizer),
                ),
            }
        )
        if progress is not None:
            progress(case_index, total_cases)
    return records


def estimate_cost(
    retrieval_records: Sequence[Mapping[str, Any]] = (),
    answer_records: Sequence[Mapping[str, Any]] = (),
    pricing: Mapping[str, Any] | None = None,
    matrix_records: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Estimate call counts, token usage and cost from record usage fields."""
    totals = {key: 0 for key in _USAGE_KEYS}
    for record in (
        list(retrieval_records) + list(matrix_records) + list(answer_records)
    ):
        usage = record.get("usage") or {}
        if not isinstance(usage, Mapping):
            continue
        for key in _USAGE_KEYS:
            value = usage.get(key, 0)
            if isinstance(value, (int, float)):
                totals[key] += int(value)

    source = pricing if isinstance(pricing, Mapping) else {}
    currency = str(source.get("currency") or "CNY")
    prices: dict[str, float | None] = {}
    for key in _PRICE_KEYS:
        raw_price = source.get(key)
        if raw_price is None:
            prices[key] = None
            continue
        try:
            prices[key] = float(raw_price)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid price for {key!r}: {raw_price!r}") from exc

    token_totals = {
        "embedding": totals["embedding_tokens"],
        "rerank": totals["rerank_tokens"],
        "llm_input": totals["llm_input_tokens"],
        "llm_output": totals["llm_output_tokens"],
    }
    costs: dict[str, float | None] = {}
    for key in _PRICE_KEYS:
        price = prices[key]
        costs[key] = (
            None
            if price is None
            else token_totals[key] / _TOKENS_PER_MILLION * price
        )
    known_costs = [value for value in costs.values() if value is not None]
    costs["total"] = float(sum(known_costs)) if known_costs else None
    missing_prices = [key for key in _PRICE_KEYS if prices[key] is None]
    return {
        "currency": currency,
        "pricing": prices,
        "calls": {
            "embedding": totals["embedding_calls"],
            "translation_llm": totals["translation_calls"],
            "rerank": totals["rerank_calls"],
            "answer_llm": totals["answer_calls"],
        },
        "tokens": {
            **token_totals,
            "query": totals["query_tokens"],
            "document": totals["document_tokens"],
        },
        "costs": costs,
        "complete": not missing_prices,
        "missing_prices": missing_prices,
    }


def _mean_or_none(values: Sequence[float]) -> float | None:
    """Return the arithmetic mean, or None for an empty sequence."""
    if not values:
        return None
    return float(sum(values) / len(values))


def _cluster_label(record: Mapping[str, Any], index: int) -> str:
    """Return the item id shared by the language versions of a question."""
    return str(record.get("item_id") or record.get("case_id") or f"#{index}")


def _metric_summary(values: Sequence[float], clusters: Sequence[str]) -> dict[str, Any]:
    """Return mean, bootstrap 95% CI (resampling items) and sample sizes."""
    if not values:
        return {"mean": None, "ci_low": None, "ci_high": None, "n": 0, "n_items": 0}
    low, high = bootstrap_ci(values, clusters=clusters)
    return {
        "mean": _mean_or_none(values),
        "ci_low": float(low),
        "ci_high": float(high),
        "n": len(values),
        "n_items": len(set(clusters)),
    }


def _summarize_records(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Summarize one slice of retrieval records with metric CIs."""
    valid = [record for record in records if not record.get("error")]
    metrics: dict[str, dict[str, Any]] = {}
    for metric in _METRIC_KEYS:
        scored = [
            (float(record[metric]), _cluster_label(record, index))
            for index, record in enumerate(valid)
            if isinstance(record.get(metric), (int, float))
        ]
        metrics[metric] = _metric_summary(
            [value for value, _ in scored], [label for _, label in scored]
        )
    return {
        "n": len(records),
        "n_valid": len(valid),
        "n_errors": len(records) - len(valid),
        "metrics": metrics,
    }


def _experiment_order(
    records: Sequence[Mapping[str, Any]],
) -> list[str]:
    """Collect experiment names in first-seen order."""
    names: list[str] = []
    for record in records:
        name = record.get("experiment")
        if name is not None and str(name) not in names:
            names.append(str(name))
    return names


def _aggregate_matrix(
    matrix_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Aggregate matrix records into per-experiment 3x3 tables."""
    matrix_summary: dict[str, Any] = {}
    for experiment in _experiment_order(matrix_records):
        subset = [
            record
            for record in matrix_records
            if str(record.get("experiment")) == experiment
        ]
        valid = [record for record in subset if not record.get("error")]
        question_languages = sorted(
            {
                str(record.get("question_language") or "und")
                for record in valid
            }
        )
        doc_languages = sorted(
            {str(record.get("doc_language") or "und") for record in valid}
        )
        if not question_languages and not doc_languages:
            question_languages = sorted(
                {
                    str(record.get("question_language") or "und")
                    for record in subset
                }
            )
            doc_languages = sorted(
                {str(record.get("doc_language") or "und") for record in subset}
            )
        cells: list[dict[str, Any]] = []
        table: dict[str, dict[str, dict[str, Any]]] = {}
        for question_language in question_languages:
            table[question_language] = {}
            for doc_language in doc_languages:
                cell_records = [
                    record
                    for record in valid
                    if str(record.get("question_language") or "und")
                    == question_language
                    and str(record.get("doc_language") or "und") == doc_language
                ]
                recall_values = [
                    float(record["recall@5"])
                    for record in cell_records
                    if isinstance(record.get("recall@5"), (int, float))
                ]
                mrr_values = [
                    float(record["mrr@10"])
                    for record in cell_records
                    if isinstance(record.get("mrr@10"), (int, float))
                ]
                cell = {
                    "question_language": question_language,
                    "doc_language": doc_language,
                    "n": len(cell_records),
                    "recall@5": _mean_or_none(recall_values),
                    "mrr@10": _mean_or_none(mrr_values),
                }
                cells.append(cell)
                table[question_language][doc_language] = {
                    "n": cell["n"],
                    "recall@5": cell["recall@5"],
                    "mrr@10": cell["mrr@10"],
                }
        matrix_summary[experiment] = {
            "languages": question_languages,
            "doc_languages": doc_languages,
            "cells": cells,
            "table": table,
            "n": len(valid),
            "n_errors": len(subset) - len(valid),
        }
    return matrix_summary


def _aggregate_answers(
    answer_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Aggregate refusal confusion and citation accuracy for answers."""
    valid = [record for record in answer_records if not record.get("error")]
    confusion = refusal_confusion(
        [
            (bool(record.get("answerable")), bool(record.get("answered")))
            for record in valid
        ]
    )
    scored = [
        (float(record["citation_accuracy"]), _cluster_label(record, index))
        for index, record in enumerate(valid)
        if isinstance(record.get("citation_accuracy"), (int, float))
    ]
    accuracy_values = [value for value, _ in scored]
    # Answers without any citation have no citation accuracy; report how many there are
    # instead of dropping them silently.
    answered = [
        record for record in valid if record.get("answerable") and record.get("answered")
    ]
    n_cited = sum(1 for record in answered if record.get("citations"))
    by_language: dict[str, Any] = {}
    for language in sorted(
        {str(record.get("question_language") or "und") for record in valid}
    ):
        language_records = [
            record
            for record in valid
            if str(record.get("question_language") or "und") == language
        ]
        language_accuracy = [
            float(record["citation_accuracy"])
            for record in language_records
            if isinstance(record.get("citation_accuracy"), (int, float))
        ]
        by_language[language] = {
            "n": len(language_records),
            "refusal_confusion": refusal_confusion(
                [
                    (
                        bool(record.get("answerable")),
                        bool(record.get("answered")),
                    )
                    for record in language_records
                ]
            ),
            "citation_accuracy_mean": _mean_or_none(language_accuracy),
        }
    return {
        "n": len(answer_records),
        "n_valid": len(valid),
        "n_errors": len(answer_records) - len(valid),
        "refusal_confusion": confusion,
        "citation_accuracy": {
            **_metric_summary(accuracy_values, [label for _, label in scored]),
        },
        "citation_coverage": {
            "answered": len(answered),
            "with_citations": n_cited,
            "rate": n_cited / len(answered) if answered else None,
        },
        "by_question_language": by_language,
    }


def _percentile(values: Sequence[float], quantile: float) -> float | None:
    """Return a linearly interpolated percentile or None for empty values."""
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _timing_summary(
    records: Sequence[Mapping[str, Any]],
    preferred_keys: Sequence[str] = (),
) -> dict[str, Any]:
    """Compute p50/p95/mean latencies for every timing step in records."""
    valid = [record for record in records if not record.get("error")]
    timings_by_record = [
        record.get("timings_ms")
        for record in valid
        if isinstance(record.get("timings_ms"), Mapping)
    ]
    discovered: list[str] = []
    for key in preferred_keys:
        discovered.append(key)
    for timings in timings_by_record:
        for key in timings:
            if str(key) not in discovered:
                discovered.append(str(key))
    p50: dict[str, float | None] = {}
    p95: dict[str, float | None] = {}
    mean_values: dict[str, float | None] = {}
    counts: dict[str, int] = {}
    for key in discovered:
        values = [
            float(timings[key])
            for timings in timings_by_record
            if key in timings and isinstance(timings[key], (int, float))
        ]
        p50[key] = _percentile(values, 0.50)
        p95[key] = _percentile(values, 0.95)
        mean_values[key] = _mean_or_none(values)
        counts[key] = len(values)
    return {
        "count": len(valid),
        "p50": p50,
        "p95": p95,
        "mean": mean_values,
        "n_timings": counts,
        "p50_total_ms": p50.get("total"),
        "p95_total_ms": p95.get("total"),
    }


def _worst_cases(
    retrieval_records: Sequence[Mapping[str, Any]],
    experiment: str,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Select the worst cases under one experiment for the report."""
    valid = [record for record in retrieval_records if not record.get("error")]
    if not valid:
        return []
    candidates = [
        record for record in valid if str(record.get("experiment")) == experiment
    ]
    if not candidates:
        candidates = valid

    def sort_key(record: Mapping[str, Any]) -> tuple[Any, ...]:
        return (
            float(record.get("recall@10") or 0.0),
            float(record.get("mrr@10") or 0.0),
            float(record.get("ndcg@10") or 0.0),
            float(record.get("evidence_recall@5") or 0.0),
            str(record.get("case_id") or ""),
        )

    worst: list[dict[str, Any]] = []
    for record in sorted(candidates, key=sort_key)[:limit]:
        hits = record.get("hits") or []
        top_hits = [
            {
                "filename": hit.get("filename"),
                "page": hit.get("page"),
                "language": hit.get("language"),
                "relevant": bool(hit.get("relevant")),
            }
            for hit in hits[:3]
            if isinstance(hit, Mapping)
        ]
        worst.append(
            {
                "case_id": record.get("case_id"),
                "item_id": record.get("item_id"),
                "experiment": record.get("experiment"),
                "question": record.get("question", ""),
                "question_language": record.get("question_language"),
                "expected_files": list(record.get("expected_files") or []),
                "recall@10": record.get("recall@10"),
                "mrr@10": record.get("mrr@10"),
                "top_hits": top_hits,
            }
        )
    return worst


def _extract_records(
    container: Mapping[str, Any],
    keys: Sequence[str],
    fallback: Sequence[Mapping[str, Any]] | None,
) -> list[Mapping[str, Any]]:
    """Read one record list from a multi-mode container with a fallback."""
    for key in keys:
        if key in container:
            value = container.get(key)
            return list(value) if value else []
    return list(fallback) if fallback else []


def aggregate(
    records: Sequence[Mapping[str, Any]] | Mapping[str, Any],
    *,
    matrix_records: Sequence[Mapping[str, Any]] | None = None,
    answer_records: Sequence[Mapping[str, Any]] | None = None,
    pricing: Mapping[str, Any] | None = None,
    worst_experiment: str = "E_full",
) -> dict[str, Any]:
    """Aggregate retrieval, matrix and answer records into one summary dict."""
    if isinstance(records, Mapping):
        retrieval_records = _extract_records(
            records,
            ("retrieval", "records_retrieval"),
            None,
        )
        matrix_list = _extract_records(
            records,
            ("matrix", "records_matrix"),
            matrix_records,
        )
        answer_list = _extract_records(
            records,
            ("answers", "records_answers"),
            answer_records,
        )
    else:
        retrieval_records = list(records)
        matrix_list = list(matrix_records or [])
        answer_list = list(answer_records or [])

    experiments_order = _experiment_order(retrieval_records)
    experiments_summary = {
        experiment: _summarize_records(
            [
                record
                for record in retrieval_records
                if str(record.get("experiment")) == experiment
            ]
        )
        for experiment in experiments_order
    }

    groups_summary: dict[str, dict[str, Any]] = {}
    for group_name in ("same_language", "cross_lingual"):
        groups_summary[group_name] = {}
        for experiment in experiments_order:
            subset = [
                record
                for record in retrieval_records
                if str(record.get("experiment")) == experiment
                and (
                    ("cross_lingual" if record.get("cross_lingual") else "same_language")
                    == group_name
                )
            ]
            groups_summary[group_name][experiment] = _summarize_records(subset)

    question_languages = sorted(
        {
            str(record.get("question_language") or "und")
            for record in retrieval_records
        }
    )
    by_language: dict[str, dict[str, Any]] = {}
    for language in question_languages:
        by_language[language] = {}
        for experiment in experiments_order:
            subset = [
                record
                for record in retrieval_records
                if str(record.get("experiment")) == experiment
                and str(record.get("question_language") or "und") == language
            ]
            by_language[language][experiment] = _summarize_records(subset)

    valid_retrieval = [
        record for record in retrieval_records if not record.get("error")
    ]
    matrix_summary = _aggregate_matrix(matrix_list)
    answers_summary = _aggregate_answers(answer_list)
    answers_summary["timings_ms"] = _timing_summary(
        answer_list, preferred_keys=("retrieval", "generation", "total")
    )
    retrieval_latency = _timing_summary(valid_retrieval)
    matrix_latency = _timing_summary(matrix_list)
    by_experiment_latency: dict[str, Any] = {}
    for experiment in experiments_order:
        experiment_records = [
            record
            for record in valid_retrieval
            if str(record.get("experiment")) == experiment
        ]
        timing = _timing_summary(experiment_records)
        by_experiment_latency[experiment] = {
            "p50_total_ms": timing.get("p50_total_ms"),
            "p95_total_ms": timing.get("p95_total_ms"),
            "p50": timing.get("p50"),
            "p95": timing.get("p95"),
            "count": timing.get("count"),
        }

    cost_summary = estimate_cost(
        retrieval_records,
        answer_records=answer_list,
        pricing=pricing,
        matrix_records=matrix_list,
    )
    error_count = sum(
        1 for record in retrieval_records if record.get("error")
    )
    return {
        "counts": {
            "retrieval_records": len(retrieval_records),
            "retrieval_errors": error_count,
            "cases": len(
                {
                    str(record.get("case_id"))
                    for record in retrieval_records
                    if record.get("case_id") is not None
                }
            ),
            "matrix_records": len(matrix_list),
            "answer_records": len(answer_list),
        },
        "experiments": experiments_summary,
        "groups": groups_summary,
        "by_question_language": by_language,
        "matrix": matrix_summary,
        "answers": answers_summary,
        "latency": {
            "retrieval": retrieval_latency,
            "matrix": matrix_latency,
            "answers": answers_summary["timings_ms"],
            "by_experiment": by_experiment_latency,
        },
        "cost": cost_summary,
        "worst_cases": _worst_cases(
            retrieval_records, worst_experiment
        ),
    }
