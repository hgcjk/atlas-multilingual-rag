import json
import math

import pytest
from pydantic import ValidationError

from app.evaluation.dataset import (
    EvalCase,
    Evidence,
    evidence_languages,
    load_dataset,
    validate_against_corpus,
)
from app.evaluation.matching import (
    chunk_matches_evidence,
    normalize_text,
    relevance_labels,
)
from app.evaluation.metrics import (
    bootstrap_ci,
    evidence_recall_at_k,
    mean,
    mrr_at_k,
    ndcg_at_k,
    paired_difference,
    recall_at_k,
    refusal_confusion,
)

QUOTE = "The quick brown fox jumps over the lazy dog."


class _FakePath:
    """In-memory path exposing the subset load_dataset relies on."""

    def __init__(self, text: str, name: str = "fake.jsonl") -> None:
        self._text = text
        self._name = name

    def read_text(self, encoding: str = "utf-8") -> str:
        return self._text

    def __str__(self) -> str:
        return self._name


class _FakeTarget:
    def __init__(self, exists: bool) -> None:
        self._exists = exists

    def exists(self) -> bool:
        return self._exists


class _FakeCorpus:
    def __init__(self, existing: set[str]) -> None:
        self._existing = existing

    def __truediv__(self, relative: str) -> _FakeTarget:
        return _FakeTarget(relative in self._existing)


def _case_payload(case_id: str = "q1", **overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "id": case_id,
        "question": "What is the rule?",
        "question_language": "en",
        "answerable": True,
        "evidence": [{"file": "en/doc.pdf", "page": 1, "quote": QUOTE}],
    }
    payload.update(overrides)
    return payload


# Dataset models and loading


def test_evidence_and_case_validation_accept_valid_inputs() -> None:
    evidence = Evidence(file=" en/doc.pdf ", quote=f"  {QUOTE}  ")
    assert evidence.file == "en/doc.pdf"
    assert evidence.quote == QUOTE

    case = EvalCase.model_validate(_case_payload())
    assert case.answerable is True
    assert len(case.evidence) == 1
    assert case.tags == []

    refusal = EvalCase.model_validate(_case_payload("u1", answerable=False, evidence=[]))
    assert refusal.answerable is False
    assert refusal.evidence == []


def test_evidence_rejects_short_or_empty_quote_and_empty_file() -> None:
    with pytest.raises(ValidationError):
        Evidence(file="en/doc.pdf", quote="   too short   ")
    with pytest.raises(ValidationError):
        Evidence(file="   ", quote=QUOTE)
    with pytest.raises(ValidationError):
        Evidence(file="en/doc.pdf", quote=" " * 20)


def test_case_requires_evidence_consistency_and_nonempty_id() -> None:
    with pytest.raises(ValidationError):
        EvalCase.model_validate(_case_payload(evidence=[]))
    with pytest.raises(ValidationError):
        EvalCase.model_validate(
            _case_payload(answerable=False, evidence=[{"file": "en/doc.pdf", "quote": QUOTE}])
        )
    with pytest.raises(ValidationError):
        EvalCase.model_validate(_case_payload(case_id="   "))


def test_load_dataset_skips_comments_and_blank_lines() -> None:
    lines = [
        "// dataset comment",
        "",
        json.dumps(_case_payload("q1")),
        "   ",
        "   // indented comment",
        json.dumps(
            _case_payload(
                "q2",
                answerable=False,
                evidence=[],
                question_language="zh",
            )
        ),
    ]
    cases = load_dataset(_FakePath("\n".join(lines)))
    assert [case.id for case in cases] == ["q1", "q2"]
    assert cases[1].question_language == "zh"


def test_load_dataset_reports_line_number_for_bad_json() -> None:
    text = "// header\n\n{not valid json}\n"
    with pytest.raises(ValueError) as excinfo:
        load_dataset(_FakePath(text))
    assert "line 3" in str(excinfo.value)


def test_load_dataset_reports_line_number_for_validation_error() -> None:
    bad = _case_payload("q1", evidence=[])
    text = f"// header\n{json.dumps(bad)}\n"
    with pytest.raises(ValueError) as excinfo:
        load_dataset(_FakePath(text))
    assert "line 2" in str(excinfo.value)


def test_load_dataset_rejects_duplicate_ids_with_line_number() -> None:
    text = f"{json.dumps(_case_payload('dup'))}\n\n{json.dumps(_case_payload('dup'))}\n"
    with pytest.raises(ValueError) as excinfo:
        load_dataset(_FakePath(text))
    message = str(excinfo.value)
    assert "line 3" in message
    assert "dup" in message


def test_evidence_languages_reads_first_path_segment() -> None:
    case = EvalCase.model_validate(
        _case_payload(
            evidence=[
                {"file": "en/a.pdf", "quote": QUOTE},
                {"file": "zh/b.pdf", "quote": QUOTE},
                {"file": "en/c.pdf", "quote": QUOTE},
            ]
        )
    )
    assert evidence_languages(case) == {"en", "zh"}


def test_validate_against_corpus_reports_missing_and_misplaced() -> None:
    pages = {
        "en/present.pdf": {1: "Alpha beta gamma\ndelta epsilon zeta eta theta."},
        "en/missing_quote.pdf": {1: "Something completely different here."},
        "en/wrong_page.pdf": {
            1: "Intro text only on the first page.",
            2: "The quote lives on the second page.",
        },
    }
    cases = [
        EvalCase.model_validate(
            _case_payload(
                "ok",
                evidence=[
                    {
                        "file": "en/present.pdf",
                        "page": 1,
                        "quote": "Alpha beta gamma delta epsilon",
                    }
                ],
            )
        ),
        EvalCase.model_validate(
            _case_payload(
                "missing-file",
                evidence=[{"file": "en/nope.pdf", "page": 1, "quote": QUOTE}],
            )
        ),
        EvalCase.model_validate(
            _case_payload(
                "missing-quote",
                evidence=[
                    {
                        "file": "en/missing_quote.pdf",
                        "page": 1,
                        "quote": "This quote is not present anywhere.",
                    }
                ],
            )
        ),
        EvalCase.model_validate(
            _case_payload(
                "wrong-page",
                evidence=[
                    {
                        "file": "en/wrong_page.pdf",
                        "page": 1,
                        "quote": "The quote lives on the second page.",
                    }
                ],
            )
        ),
    ]

    problems = validate_against_corpus(
        cases,
        _FakeCorpus(set(pages)),
        lambda filename: pages[filename],
    )

    assert len(problems) == 3
    joined = "\n".join(problems)
    assert "missing-file" in joined
    assert "file not found: en/nope.pdf" in joined
    assert "missing-quote" in joined
    assert "not found in any page of en/missing_quote.pdf" in joined
    assert "wrong-page" in joined
    assert "page(s) 2" in joined
    assert "annotated page 1" in joined


# Text normalization and evidence matching


def test_normalize_text_handles_cjk_french_quotes_dashes_and_whitespace() -> None:
    assert normalize_text("L’étudiant\u00a0français\n« prêt »") == "létudiantfrançaisprêt"
    assert normalize_text("A–B—C‐D") == "a-b-c-d"
    assert normalize_text("中文 \n 测试") == "中文测试"


def test_chunk_matches_evidence_normalizes_and_ignores_page() -> None:
    evidence = Evidence(
        file="fr/doc.pdf",
        page=99,
        quote="« Université du Mans » — règlement 2026",
    )
    chunk = "Préambule.\nUniversité du Mans – règlement\n2026"
    assert chunk_matches_evidence("fr/doc.pdf", chunk, evidence) is True
    assert chunk_matches_evidence("fr\\doc.pdf", chunk, evidence) is True
    assert chunk_matches_evidence("fr/other.pdf", chunk, evidence) is False

    chinese = Evidence(file="zh/doc.pdf", quote="本平台支持多种语言检索与评估功能")
    assert chunk_matches_evidence(
        "zh/doc.pdf", "本平台支持多种\n语言检索与评估 功能", chinese
    )


def test_chunk_matches_evidence_accepts_quote_split_across_two_chunks() -> None:
    quote = (
        "The quick brown fox jumps over the lazy dog and keeps running across the field."
    )
    evidence = Evidence(file="en/split.pdf", quote=quote)
    first_chunk = "Prefix context " + quote[:45]
    second_chunk = quote[-45:] + " trailing context"

    assert chunk_matches_evidence("en/split.pdf", first_chunk, evidence) is True
    assert chunk_matches_evidence("en/split.pdf", second_chunk, evidence) is True
    assert chunk_matches_evidence("en/other.pdf", first_chunk, evidence) is False


def test_chunk_matches_evidence_short_quote_does_not_use_partial_edges() -> None:
    quote = "The quick brown fox"
    evidence = Evidence(file="en/short.pdf", quote=quote)
    assert chunk_matches_evidence("en/short.pdf", "The quick", evidence) is False
    assert chunk_matches_evidence("en/short.pdf", "brown fox", evidence) is False
    assert chunk_matches_evidence("en/short.pdf", "See: The quick brown fox.", evidence) is True


def test_relevance_labels_marks_each_hit() -> None:
    evidence = [Evidence(file="en/doc.pdf", quote=QUOTE)]
    hits = [
        ("en/doc.pdf", f"Start. {QUOTE} End."),
        ("en/doc.pdf", "Unrelated content about something else."),
        ("fr/doc.pdf", QUOTE),
    ]
    assert relevance_labels(hits, evidence) == [True, False, False]


# Retrieval metrics


def test_recall_at_k_is_hit_rate() -> None:
    labels = [False, True, False, True]
    assert recall_at_k(labels, n_relevant=2, k=1) == 0.0
    assert recall_at_k(labels, n_relevant=2, k=2) == 1.0
    assert recall_at_k(labels, n_relevant=2, k=10) == 1.0
    assert recall_at_k([False, False], n_relevant=1, k=5) == 0.0
    assert recall_at_k([True], n_relevant=0, k=1) == 0.0


def test_evidence_recall_at_k_counts_covered_evidence() -> None:
    evidence = [
        Evidence(file="en/a.pdf", quote="alpha evidence quote number one"),
        Evidence(file="en/a.pdf", quote="beta evidence quote number two"),
        Evidence(file="en/b.pdf", quote="gamma evidence quote number three"),
    ]
    hits = [
        ("en/a.pdf", "Context alpha evidence quote number one context"),
        ("en/b.pdf", "completely unrelated text"),
        ("en/b.pdf", "Context gamma evidence quote number three context"),
    ]
    assert evidence_recall_at_k(hits, evidence, 1) == pytest.approx(1 / 3)
    assert evidence_recall_at_k(hits, evidence, 2) == pytest.approx(1 / 3)
    assert evidence_recall_at_k(hits, evidence, 3) == pytest.approx(2 / 3)
    assert evidence_recall_at_k(hits, [], 3) == 0.0
    assert evidence_recall_at_k(hits, evidence, 0) == 0.0


def test_mrr_at_k_hand_examples() -> None:
    labels = [False, False, True]
    assert mrr_at_k(labels, 3) == pytest.approx(1 / 3)
    assert mrr_at_k(labels, 2) == 0.0
    assert mrr_at_k(labels) == pytest.approx(1 / 3)
    assert mrr_at_k([False, False], 10) == 0.0
    assert mrr_at_k([True, False]) == 1.0


def test_ndcg_at_k_hand_and_edge_cases() -> None:
    labels = [True, False, True]
    expected = (1.0 + 1.0 / math.log2(4)) / (1.0 + 1.0 / math.log2(3))
    assert ndcg_at_k(labels, k=3) == pytest.approx(expected)
    assert ndcg_at_k(labels, k=1) == pytest.approx(1.0)
    assert ndcg_at_k([False, False], k=5) == 0.0
    assert ndcg_at_k([], k=5) == 0.0
    assert ndcg_at_k([True, True, True], k=10) == pytest.approx(1.0)
    assert ndcg_at_k([True, False], k=1, n_relevant=2) == pytest.approx(1.0)


def test_ndcg_at_k_handles_more_relevant_chunks_than_evidence() -> None:
    # One evidence item can match several chunks; nDCG must stay within [0, 1].
    labels = [True, True, False, True]
    expected = (1.0 + 1.0 / math.log2(3) + 1.0 / math.log2(5)) / (
        1.0 + 1.0 / math.log2(3) + 1.0 / math.log2(4)
    )
    value = ndcg_at_k(labels, k=4, n_relevant=1)
    assert value == pytest.approx(expected)
    assert 0.0 <= value <= 1.0

    # All top-k hits relevant saturates at 1.0 regardless of n_relevant.
    assert ndcg_at_k([True, True, True], k=3, n_relevant=1) == pytest.approx(1.0)
    assert ndcg_at_k([True] * 5, k=10, n_relevant=1) == pytest.approx(1.0)


def test_mean_and_bootstrap_ci_reproducible_and_contains_mean() -> None:
    values = [0.0, 1.0, 1.0, 0.0, 1.0, 1.0]
    assert mean([1.0, 2.0, 3.0, 4.0]) == pytest.approx(2.5)
    assert mean([]) == 0.0

    low, high = bootstrap_ci(values, n=500, seed=7)
    assert low <= mean(values) <= high
    assert bootstrap_ci(values, n=500, seed=7) == (low, high)
    assert bootstrap_ci([0.5], n=100, seed=0) == (0.5, 0.5)
    assert bootstrap_ci([], n=100) == (0.0, 0.0)


def test_cluster_bootstrap_is_wider_for_correlated_cases() -> None:
    # 10 items x 3 languages, all versions of an item share the same outcome.
    values = [float(item % 2) for item in range(10) for _ in range(3)]
    clusters = [f"q{item}" for item in range(10) for _ in range(3)]
    low, high = bootstrap_ci(values, n=2000, seed=1)
    c_low, c_high = bootstrap_ci(values, n=2000, seed=1, clusters=clusters)
    assert c_low <= mean(values) <= c_high
    assert (c_high - c_low) > 1.4 * (high - low)
    assert bootstrap_ci([1.0, 0.0], clusters=["a", "a"]) == (0.5, 0.5)
    with pytest.raises(ValueError):
        bootstrap_ci([1.0, 0.0], clusters=["a"])


def test_paired_difference_uses_shared_cases_and_items() -> None:
    clusters = {f"q{i}-{lang}": f"q{i}" for i in range(6) for lang in ("en", "fr")}
    baseline = {case_id: 0.0 for case_id in clusters}
    candidate = {case_id: 1.0 for case_id in clusters}
    result = paired_difference(baseline, candidate, clusters, n=200)
    assert (result["mean"], result["ci_low"], result["ci_high"]) == (1.0, 1.0, 1.0)
    assert (result["n"], result["n_items"]) == (12, 6)
    del candidate["q0-en"]
    assert paired_difference(baseline, candidate, clusters, n=50)["n"] == 11
    assert paired_difference({}, candidate, clusters)["mean"] is None


def test_refusal_confusion_counts_and_rates() -> None:
    result = refusal_confusion(
        [
            (True, True),
            (True, True),
            (True, False),
            (False, False),
            (False, True),
        ]
    )
    assert result["correct_answer"] == 2
    assert result["correct_refusal"] == 1
    assert result["false_refusal"] == 1
    assert result["false_answer"] == 1
    assert result["refusal_accuracy"] == pytest.approx(3 / 5)
    assert result["false_refusal_rate"] == pytest.approx(1 / 3)
    assert result["false_answer_rate"] == pytest.approx(1 / 2)

    empty = refusal_confusion([])
    assert empty["correct_answer"] == 0
    assert empty["refusal_accuracy"] is None
    assert empty["false_refusal_rate"] is None
    assert empty["false_answer_rate"] is None

    only_answerable = refusal_confusion([(True, True)])
    assert only_answerable["false_refusal_rate"] == 0.0
    assert only_answerable["false_answer_rate"] is None

    only_unanswerable = refusal_confusion([(False, False)])
    assert only_unanswerable["false_refusal_rate"] is None
    assert only_unanswerable["false_answer_rate"] == 0.0


def test_locate_quote_pages_single_and_straddling():
    from app.evaluation.dataset import locate_quote_pages

    pages = {1: "Intro text.", 2: "The first global stocktake in", 3: "2023 and every five years."}
    assert locate_quote_pages("Intro text", pages) == [1]
    # quote split across the page break between pages 2 and 3 -> first page
    assert locate_quote_pages("global stocktake in 2023 and every", pages) == [2]
    assert locate_quote_pages("not there", pages) == []


def test_correct_evidence_pages_moves_annotation_to_real_page():
    from app.evaluation.dataset import EvalCase, Evidence
    from scripts.drafts_to_dataset import correct_evidence_pages

    case = EvalCase(
        id="c1", question="q?", question_language="en",
        evidence=[Evidence(file="en/a.pdf", page=1, quote="every five years thereafter")],
    )
    pages = {1: "start", 2: "stocktake in 2023 and every five years thereafter."}
    fixed, n = correct_evidence_pages([case], lambda f: pages)
    assert n == 1 and fixed[0].evidence[0].page == 2
