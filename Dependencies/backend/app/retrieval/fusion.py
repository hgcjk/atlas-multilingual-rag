"""Reciprocal Rank Fusion across named retrieval channels."""

from __future__ import annotations


def reciprocal_rank_fusion(
    rankings: dict[str, list[str]],
    k: int = 60,
    weights: dict[str, float] | None = None,
) -> list[tuple[str, float]]:
    """Fuse per-channel id rankings into a single score-sorted list.

    Each channel contributes ``weight / (k + rank)`` where rank starts at 1.
    Repeated ids inside one channel only count at their first occurrence.
    Ties are broken by ascending id string for deterministic output.
    """
    scores: dict[str, float] = {}
    for channel, ids in rankings.items():
        weight = 1.0 if weights is None else float(weights.get(channel, 1.0))
        seen: set[str] = set()
        for rank, item in enumerate(ids, start=1):
            if item in seen:
                continue
            seen.add(item)
            scores[item] = scores.get(item, 0.0) + weight / (k + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
