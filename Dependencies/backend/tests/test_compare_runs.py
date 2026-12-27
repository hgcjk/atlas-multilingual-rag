"""Tests for the offline run comparison script."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.compare_runs import compare, load_configuration


def _write_run(root: Path) -> None:
    run = root / "run1"
    run.mkdir()
    rows = [
        {
            "case_id": f"q{item}-{lang}",
            "item_id": f"q{item}",
            "experiment": experiment,
            "cross_lingual": lang == "zh",
            "mrr@10": score,
        }
        for item in range(4)
        for lang in ("en", "zh")
        for experiment, score in (("A", 0.25), ("B", 0.75))
    ]
    (run / "records_retrieval.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows), encoding="utf-8"
    )


def test_compare_two_configurations(tmp_path: Path) -> None:
    _write_run(tmp_path)
    a = load_configuration("run1:A", tmp_path)
    b = load_configuration("run1:B", tmp_path)
    result = compare(a, b, "mrr@10")
    assert result["mean"] == pytest.approx(0.5)
    assert (result["n"], result["n_items"]) == (8, 4)
    assert compare(a, b, "mrr@10", cross_lingual_only=True)["n"] == 4


def test_bad_specification_is_rejected(tmp_path: Path) -> None:
    _write_run(tmp_path)
    with pytest.raises(ValueError):
        load_configuration("run1", tmp_path)
    with pytest.raises(ValueError):
        load_configuration("run1:missing", tmp_path)
