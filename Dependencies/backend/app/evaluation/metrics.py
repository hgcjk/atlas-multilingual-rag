"""Retrieval and answer-refusal metrics for offline evaluation."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence

from app.evaluation.dataset import Evidence
from app.evaluation.matching import chunk_matches_evidence


def recall_at_k(labels: Sequence[bool], n_relevant: int, k: int) -> float:
    """Compute hit rate / success@k (kept under the recall_at_k name).

    This is 1.0 when at least one of the top ``k`` ranked results is relevant
    and 0.0 otherwise. Because a single chunk can match multiple evidence
    items, per-evidence recall is provided by :func:`evidence_recall_at_k`.
    """
    if k <= 0 or n_relevant <= 0:
        return 0.0
    return 1.0 if any(labels[:k]) else 0.0


def evidence_recall_at_k(
    hits: list[tuple[str, str]],
    evidence: list[Evidence],
    k: int,
) -> float:
    """Return the fraction of evidence items covered by the top ``k`` hits."""
    if not evidence or k <= 0:
        return 0.0
    top_hits = hits[:k]
    covered = sum(
        1
        for item in evidence
        if any(chunk_matches_evidence(filename, content, item) for filename, content in top_hits)
    )
    return covered / len(evidence)


def mrr_at_k(labels: Sequence[bool], k: int = 10) -> float:
    """Return the reciprocal rank of the first relevant result within top ``k``."""
    if k <= 0:
        return 0.0
    for rank, relevant in enumerate(labels[:k], start=1):
        if relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    labels: Sequence[bool],
    k: int = 10,
    n_relevant: int | None = None,
) -> float:
    """Compute binary nDCG@k with an ideal ranking capped at ``k`` items.

    A single evidence item may match several chunks (overlapping chunks,
    cross-page splits or parallel translations), so the number of relevant
    hits in the top ``k`` can exceed ``n_relevant``. The ideal ranking
    therefore uses ``min(k, max(n_relevant or 0, relevant hits in top k))``
    relevant items and the returned score is always within ``[0, 1]``.
    """
    if k <= 0:
        return 0.0
    dcg = 0.0
    for rank, relevant in enumerate(labels[:k], start=1):
        if relevant:
            dcg += 1.0 / math.log2(rank + 1)

    top_k_relevant = sum(1 for relevant in labels[:k] if relevant)
    if n_relevant is None:
        relevant_count = sum(1 for relevant in labels if relevant)
    else:
        relevant_count = n_relevant
    ideal_count = min(k, max(relevant_count or 0, top_k_relevant))
    if ideal_count <= 0:
        return 0.0
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))
    if idcg == 0.0:
        return 0.0
    return min(max(dcg / idcg, 0.0), 1.0)


def mean(values: Sequence[float]) -> float:
    """Return the arithmetic mean, or 0.0 for an empty sequence."""
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def bootstrap_ci(
    values: Sequence[float],
    n: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
    clusters: Sequence[str] | None = None,
) -> tuple[float, float]:
    """Return a percentile bootstrap confidence interval for the mean.

    With ``clusters`` (one label per value) whole clusters are resampled instead of single
    values. The dataset asks every item in several languages, and those cases are correlated:
    resampling them independently would make the interval too narrow.
    """
    if clusters is not None and len(clusters) != len(values):
        raise ValueError("clusters must have the same length as values")
    if not values:
        return (0.0, 0.0)
    if n <= 0:
        center = mean(values)
        return (center, center)

    rng = random.Random(seed)
    replicates: list[float] = []
    if clusters is None:
        sample_size = len(values)
        for _ in range(n):
            sample = [values[rng.randrange(sample_size)] for _ in range(sample_size)]
            replicates.append(sum(sample) / sample_size)
    else:
        grouped: dict[str, list[float]] = {}
        for label, value in zip(clusters, values, strict=True):
            grouped.setdefault(label, []).append(value)
        totals = [(sum(group), len(group)) for group in grouped.values()]
        for _ in range(n):
            picked = [totals[rng.randrange(len(totals))] for _ in totals]
            replicates.append(
                sum(total for total, _ in picked) / sum(count for _, count in picked)
            )
    replicates.sort()

    def _percentile(probability: float) -> float:
        if len(replicates) == 1:
            return replicates[0]
        position = probability * (len(replicates) - 1)
        lower = math.floor(position)
        upper = math.ceil(position)
        if lower == upper:
            return replicates[lower]
        fraction = position - lower
        return replicates[lower] * (1.0 - fraction) + replicates[upper] * fraction

    return (_percentile(alpha / 2.0), _percentile(1.0 - alpha / 2.0))


def paired_difference(
    baseline: Mapping[str, float],
    candidate: Mapping[str, float],
    clusters: Mapping[str, str],
    n: int = 10_000,
    seed: int = 0,
) -> dict[str, float | int | None]:
    """Mean of ``candidate - baseline`` over shared case ids, with a cluster bootstrap CI.

    ``clusters`` maps a case id to its item id. The difference is supported by the data only
    when the interval excludes 0.
    """
    case_ids = sorted(set(baseline) & set(candidate))
    if not case_ids:
        return {"mean": None, "ci_low": None, "ci_high": None, "n": 0, "n_items": 0}
    differences = [candidate[case_id] - baseline[case_id] for case_id in case_ids]
    labels = [clusters.get(case_id, case_id) for case_id in case_ids]
    low, high = bootstrap_ci(differences, n=n, seed=seed, clusters=labels)
    return {
        "mean": mean(differences),
        "ci_low": low,
        "ci_high": high,
        "n": len(case_ids),
        "n_items": len(set(labels)),
    }


def refusal_confusion(
    cases_answered: Sequence[tuple[bool, bool]],
) -> dict[str, int | float | None]:
    """Summarize refusal behavior from ``(answerable, answered)`` pairs.

    ``correct_answer`` only means "answerable and not refused": whether the answer itself is
    right is not checked here.
    """
    correct_answer = 0
    correct_refusal = 0
    false_refusal = 0
    false_answer = 0

    for answerable, answered in cases_answered:
        if answerable and answered:
            correct_answer += 1
        elif answerable and not answered:
            false_refusal += 1
        elif not answerable and answered:
            false_answer += 1
        else:
            correct_refusal += 1

    total = len(cases_answered)
    answerable_total = correct_answer + false_refusal
    unanswerable_total = correct_refusal + false_answer

    refusal_accuracy = (correct_answer + correct_refusal) / total if total else None
    false_refusal_rate = false_refusal / answerable_total if answerable_total else None
    false_answer_rate = false_answer / unanswerable_total if unanswerable_total else None

    return {
        "correct_answer": correct_answer,
        "correct_refusal": correct_refusal,
        "false_refusal": false_refusal,
        "false_answer": false_answer,
        "refusal_accuracy": refusal_accuracy,
        "false_refusal_rate": false_refusal_rate,
        "false_answer_rate": false_answer_rate,
    }
