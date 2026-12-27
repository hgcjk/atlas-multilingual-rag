"""Compare two evaluated configurations case by case, without calling any API.

Reads the ``records_retrieval.jsonl`` files stored with each run and prints the mean difference
(B - A) with a 95% bootstrap interval that resamples whole items, because the language versions
of a question are not independent.

Example (from ``Dependencies/backend``)::

    uv run python -m scripts.compare_runs 20261214_224425_v2:D_hybrid_translate \
        20261214_224425_v2:E_full --metric recall@1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from app.evaluation.metrics import paired_difference

RESULTS_DIR = Path(__file__).resolve().parents[3] / "evaluation" / "results"


def load_configuration(spec: str, results_dir: Path = RESULTS_DIR) -> dict[str, dict[str, Any]]:
    """Return ``{case_id: record}`` for a ``run_id:experiment`` specification."""
    run_id, separator, experiment = spec.partition(":")
    if not separator:
        raise ValueError(f"expected run_id:experiment, got {spec!r}")
    records: dict[str, dict[str, Any]] = {}
    with (results_dir / run_id / "records_retrieval.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("experiment") == experiment and not record.get("error"):
                records[record["case_id"]] = record
    if not records:
        raise ValueError(f"no records for {spec!r}")
    return records


def compare(
    records_a: dict[str, dict[str, Any]],
    records_b: dict[str, dict[str, Any]],
    metric: str,
    cross_lingual_only: bool = False,
) -> dict[str, float | int | None]:
    """Return the paired difference ``B - A`` for one metric."""

    def scores(records: dict[str, dict[str, Any]]) -> dict[str, float]:
        return {
            case_id: float(record[metric])
            for case_id, record in records.items()
            if not cross_lingual_only or record["cross_lingual"]
        }

    clusters = {case_id: str(record["item_id"]) for case_id, record in records_a.items()}
    return paired_difference(scores(records_a), scores(records_b), clusters)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("a", help="baseline, run_id:experiment")
    parser.add_argument("b", help="candidate, run_id:experiment")
    parser.add_argument("--metric", default="mrr@10")
    parser.add_argument("--cross-lingual", action="store_true", help="cross-lingual cases only")
    args = parser.parse_args()

    result = compare(
        load_configuration(args.a), load_configuration(args.b), args.metric, args.cross_lingual
    )
    if result["mean"] is None:
        print("No shared cases.")
        return
    supported = result["ci_low"] > 0 or result["ci_high"] < 0
    print(
        f"{args.metric}: {result['mean']:+.3f} "
        f"[{result['ci_low']:+.3f}, {result['ci_high']:+.3f}] "
        f"({result['n']} cases, {result['n_items']} items) - "
        + ("interval excludes 0" if supported else "not conclusive, interval includes 0")
    )


if __name__ == "__main__":
    main()
