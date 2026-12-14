"""Offline tests for draft question generation and CSV-to-dataset conversion."""

from __future__ import annotations

import io
import json

import pytest

from app.evaluation.dataset import EvalCase, Evidence
from scripts.draft_questions import (
    AlignedQuote,
    ContentChunk,
    DraftItem,
    DraftStats,
    UnanswerableQuestion,
    align_evidence_for_language,
    build_draft_messages,
    draft_item_to_rows,
    quote_matches,
    sample_chunks,
    select_alignment_candidates,
    unanswerable_to_rows,
    write_draft_rows,
)
from scripts.drafts_to_dataset import (
    build_cases,
    cases_to_jsonl,
    parse_answerable,
    parse_draft_rows,
    row_to_case,
    rows_to_cases,
    summarize_dataset,
)


class ScriptedLLM:
    """Fake structured LLM returning scripted responses in order."""

    def __init__(self, responses: list[object]) -> None:
        self._responses = list(responses)
        self.messages: list[list[object]] = []
        self.schemas: list[type] = []

    async def generate_structured(self, messages, schema):
        self.messages.append(messages)
        self.schemas.append(schema)
        response = self._responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def _chunk(
    index: int,
    content: str,
    *,
    page: int = 1,
    language: str = "en",
) -> ContentChunk:
    return ContentChunk(
        chunk_index=index,
        page_number=page,
        content=content,
        language=language,
    )


def _row(**overrides: str) -> dict[str, str]:
    row = {
        "keep": "",
        "id": "q0001-en",
        "item_id": "q0001",
        "question_language": "en",
        "question": "What is the rule?",
        "answerable": "true",
        "reference_answer": "The rule is stated.",
        "parallel_group": "",
        "ev1_file": "en/doc.pdf",
        "ev1_page": "1",
        "ev1_quote": "The quick brown fox jumps over the lazy dog.",
        "ev2_file": "",
        "ev2_page": "",
        "ev2_quote": "",
        "ev3_file": "",
        "ev3_page": "",
        "ev3_quote": "",
        "source_preview": "preview",
        "notes": "",
    }
    row.update(overrides)
    return row


def _draft_item(**overrides: object) -> DraftItem:
    payload: dict[str, object] = {
        "question_en": "What does the fox do?",
        "question_fr": "Que fait le renard ?",
        "question_zh": "狐狸在做什么？",
        "reference_answer": "It jumps over the lazy dog.",
        "quote": "The quick brown fox jumps over the lazy dog.",
        "suitable": True,
    }
    payload.update(overrides)
    return DraftItem.model_validate(payload)


# Sampling


def test_sample_chunks_is_reproducible_with_fixed_seed() -> None:
    chunks = [_chunk(index, f"Chunk {index} " + "word " * 70) for index in range(10)]
    first = sample_chunks(chunks, 3, seed=42)
    second = sample_chunks(chunks, 3, seed=42)
    assert [chunk.chunk_index for chunk in first] == [
        chunk.chunk_index for chunk in second
    ]
    assert len(first) == 3
    assert len({chunk.chunk_index for chunk in first}) == 3


def test_sample_chunks_prefers_long_chunks_with_numbers() -> None:
    plain = [_chunk(index, "alpha beta gamma " * 30) for index in range(4)]
    numeric = [
        _chunk(10 + index, "In 2024 the value was " + "data " * 60)
        for index in range(2)
    ]
    selected = sample_chunks(plain + numeric, 2, seed=7)
    assert {chunk.chunk_index for chunk in selected} == {10, 11}


def test_sample_chunks_relaxes_when_preferred_chunks_are_insufficient() -> None:
    numeric = _chunk(1, "Report 2025 " + "content " * 50)
    long_plain = [
        _chunk(2, "content " * 50),
        _chunk(3, "content " * 50),
    ]
    short_numeric = _chunk(4, "year 2025 short")
    chunks = [numeric, *long_plain, short_numeric]

    selected = sample_chunks(chunks, 3, seed=11)
    assert {chunk.chunk_index for chunk in selected} == {1, 2, 3}

    everything = sample_chunks(chunks, 10, seed=11)
    assert {chunk.chunk_index for chunk in everything} == {1, 2, 3, 4}
    assert sample_chunks(chunks, 0, seed=11) == []
    assert sample_chunks([], 3, seed=11) == []


def test_select_alignment_candidates_uses_page_window_and_closeness() -> None:
    chunks = [
        _chunk(index, "text", page=page)
        for index, page in enumerate([1, 2, 3, 4, 5, 6, 7, 8])
    ]
    selected = select_alignment_candidates(chunks, 4, page_window=2, max_chunks=8)
    assert [chunk.page_number for chunk in selected] == [4, 3, 5, 2, 6]
    capped = select_alignment_candidates(chunks, 4, page_window=2, max_chunks=3)
    assert len(capped) == 3


# Quote validation


def test_quote_matches_verbatim_paraphrase_and_whitespace() -> None:
    passage = "The quick brown fox jumps over the lazy dog in 2024."
    assert quote_matches("The quick brown fox jumps over the lazy dog", passage) is True
    assert quote_matches("A fast brown fox leaps over a sleepy dog", passage) is False
    assert quote_matches("The quick brown fox\njumps over  the lazy dog", passage) is True

    chinese = "本平台支持多种语言检索与评估功能，便于跨语言比较。"
    assert quote_matches("本平台支持多种语言\n检索与评估 功能", chinese) is True
    assert quote_matches("本平台不支持多语言检索", chinese) is False
    assert quote_matches("   ", passage) is False


def test_build_draft_messages_wraps_passage_and_marks_untrusted_data() -> None:
    messages = build_draft_messages("Some passage with 2024 numbers.")
    assert len(messages) == 2
    assert "untrusted" in messages[0].content.lower()
    assert "<passage>" in messages[1].content
    assert "Some passage with 2024 numbers." in messages[1].content


# DraftItem to CSV rows


def test_draft_item_to_rows_creates_three_language_rows() -> None:
    item = _draft_item()
    evidence = [Evidence(file="en/doc.pdf", page=3, quote=item.quote)]
    rows = draft_item_to_rows(
        "q0001",
        item,
        evidence,
        parallel_group="grp",
        source_preview="x" * 250,
    )
    assert [row["id"] for row in rows] == ["q0001-en", "q0001-fr", "q0001-zh"]
    assert all(row["item_id"] == "q0001" for row in rows)
    assert [row["question_language"] for row in rows] == ["en", "fr", "zh"]
    assert [row["question"] for row in rows] == [
        item.question_en,
        item.question_fr,
        item.question_zh,
    ]
    assert all(row["answerable"] == "true" for row in rows)
    assert all(row["reference_answer"] == item.reference_answer for row in rows)
    assert all(row["parallel_group"] == "grp" for row in rows)
    assert all(
        row["ev1_file"] == "en/doc.pdf"
        and row["ev1_page"] == "3"
        and row["ev1_quote"] == item.quote
        for row in rows
    )
    assert all(
        not row["ev2_file"] and not row["ev2_page"] and not row["ev2_quote"]
        for row in rows
    )
    assert all(not row["ev3_file"] for row in rows)
    assert all(row["keep"] == "" for row in rows)
    assert all(len(row["source_preview"]) == 200 for row in rows)


def test_draft_item_to_rows_skips_unsuitable_items() -> None:
    item = _draft_item(suitable=False)
    assert draft_item_to_rows("q0001", item, []) == []


def test_unanswerable_to_rows_has_no_evidence_or_reference_answer() -> None:
    question = UnanswerableQuestion(
        question_en="What is the minimum wage?",
        question_fr="Quel est le salaire minimum ?",
        question_zh="最低工资是多少？",
    )
    rows = unanswerable_to_rows("u0001", question)
    assert len(rows) == 3
    assert all(row["answerable"] == "false" for row in rows)
    assert all(row["reference_answer"] == "" for row in rows)
    assert all(row["ev1_file"] == "" and row["ev1_quote"] == "" for row in rows)


# Parallel alignment


CANDIDATES = [
    ContentChunk(
        chunk_index=0,
        page_number=2,
        content=(
            "Le renard brun rapide saute par-dessus le chien paresseux en 2024."
        ),
        language="fr",
    ),
    ContentChunk(
        chunk_index=1,
        page_number=3,
        content="Un autre passage francais sans rapport avec le sujet.",
        language="fr",
    ),
]


async def test_align_evidence_accepts_verbatim_quote() -> None:
    llm = ScriptedLLM(
        [
            AlignedQuote(
                chunk_index=0,
                quote="Le renard brun rapide saute par-dessus le chien paresseux",
                found=True,
            )
        ]
    )
    stats = DraftStats()
    evidence = await align_evidence_for_language(
        llm,
        "The quick brown fox jumps over the lazy dog",
        CANDIDATES,
        "fr/doc.pdf",
        language="fr",
        stats=stats,
    )
    assert evidence is not None
    assert evidence.file == "fr/doc.pdf"
    assert evidence.page == 2
    assert evidence.quote.startswith("Le renard brun")
    assert stats.llm_calls == 1
    assert stats.llm_failures == 0
    assert len(llm.messages) == 1


async def test_align_evidence_rejects_found_false_and_missing_quote() -> None:
    llm_not_found = ScriptedLLM(
        [
            AlignedQuote(
                chunk_index=0,
                quote="Le renard brun rapide saute par-dessus le chien paresseux",
                found=False,
            )
        ]
    )
    stats = DraftStats()
    result = await align_evidence_for_language(
        llm_not_found,
        "The quick brown fox",
        CANDIDATES,
        "fr/doc.pdf",
        stats=stats,
    )
    assert result is None
    assert stats.llm_calls == 1

    llm_missing = ScriptedLLM(
        [
            AlignedQuote(
                chunk_index=0,
                quote="Cette phrase francaise n'existe pas dans le candidat.",
                found=True,
            )
        ]
    )
    stats_missing = DraftStats()
    result_missing = await align_evidence_for_language(
        llm_missing,
        "The quick brown fox",
        CANDIDATES,
        "fr/doc.pdf",
        stats=stats_missing,
    )
    assert result_missing is None
    assert stats_missing.llm_calls == 1


async def test_align_evidence_rejects_bad_index_empty_candidates_and_llm_error() -> None:
    llm_bad_index = ScriptedLLM(
        [
            AlignedQuote(
                chunk_index=9,
                quote="Le renard brun rapide saute par-dessus le chien paresseux",
                found=True,
            )
        ]
    )
    stats = DraftStats()
    assert (
        await align_evidence_for_language(
            llm_bad_index,
            "The quick brown fox",
            CANDIDATES,
            "fr/doc.pdf",
            stats=stats,
        )
        is None
    )
    assert stats.llm_calls == 1

    empty_stats = DraftStats()
    assert (
        await align_evidence_for_language(
            ScriptedLLM([]),
            "The quick brown fox",
            [],
            "fr/doc.pdf",
            stats=empty_stats,
        )
        is None
    )
    assert empty_stats.llm_calls == 0

    failing_llm = ScriptedLLM([RuntimeError("boom")])
    fail_stats = DraftStats()
    assert (
        await align_evidence_for_language(
            failing_llm,
            "The quick brown fox",
            CANDIDATES,
            "fr/doc.pdf",
            stats=fail_stats,
        )
        is None
    )
    assert fail_stats.llm_calls == 1
    assert fail_stats.llm_failures == 1


# CSV to EvalCase


def test_rows_to_cases_filters_by_keep_values() -> None:
    rows = [
        _row(id="a-en", keep="y"),
        _row(id="b-en", keep="YES"),
        _row(id="c-en", keep="1"),
        _row(id="d-en", keep="是"),
        _row(id="e-en", keep="n"),
        _row(id="f-en", keep=""),
        _row(id="g-en", keep="0"),
        _row(id="h-en", keep="no"),
    ]
    cases = rows_to_cases(rows)
    assert [case.id for case in cases] == ["a-en", "b-en", "c-en", "d-en"]


def test_parse_answerable_accepts_documented_values() -> None:
    for value in ("true", "TRUE", "1", "y", "Y", "yes"):
        assert parse_answerable(value) is True
    for value in ("false", "FALSE", "0", "n", "N", "no"):
        assert parse_answerable(value) is False
    with pytest.raises(ValueError):
        parse_answerable("maybe")


def test_row_to_case_parses_fields_and_ignores_empty_evidence_slots() -> None:
    case = row_to_case(
        _row(
            keep="y",
            id="q0001-zh",
            question="规则是什么？",
            question_language="zh",
            answerable="1",
            parallel_group="paris-agreement",
            ev2_file="fr/doc.pdf",
            ev2_page="4",
            ev2_quote="Le renard brun rapide saute par-dessus le chien paresseux.",
            notes="ok",
        )
    )
    assert case is not None
    assert case.id == "q0001-zh"
    assert case.item_id == "q0001"
    assert case.question_language == "zh"
    assert case.answerable is True
    assert case.parallel_group == "paris-agreement"
    assert case.reference_answer == "The rule is stated."
    assert case.notes == "ok"
    assert [(item.file, item.page, item.quote) for item in case.evidence] == [
        ("en/doc.pdf", 1, "The quick brown fox jumps over the lazy dog."),
        (
            "fr/doc.pdf",
            4,
            "Le renard brun rapide saute par-dessus le chien paresseux.",
        ),
    ]


def test_row_to_case_parses_unanswerable_row_without_evidence() -> None:
    case = row_to_case(
        _row(
            keep="y",
            id="u0001-en",
            item_id="u0001",
            answerable="n",
            reference_answer="",
            ev1_file="",
            ev1_page="",
            ev1_quote="",
        )
    )
    assert case is not None
    assert case.answerable is False
    assert case.evidence == []
    assert case.reference_answer is None
    assert case.parallel_group is None
    assert case.notes is None


def test_row_to_case_returns_none_when_not_kept() -> None:
    assert row_to_case(_row(keep="")) is None


def test_build_cases_reports_invalid_kept_rows() -> None:
    rows = [
        _row(keep="y", id="ok-en"),
        _row(keep="y", id="bad-en", answerable="maybe"),
        _row(keep="y", id="noev-en", ev1_file="", ev1_page="", ev1_quote=""),
    ]
    cases, problems = build_cases(rows)
    assert [case.id for case in cases] == ["ok-en"]
    assert len(problems) == 2
    assert any("bad-en" in problem for problem in problems)
    assert any("noev-en" in problem for problem in problems)


def test_parse_draft_rows_strips_utf8_bom() -> None:
    buffer = io.StringIO()
    write_draft_rows([_row(keep="y")], buffer)
    rows = parse_draft_rows(io.StringIO("\ufeff" + buffer.getvalue()))
    assert len(rows) == 1
    assert rows[0]["id"] == "q0001-en"
    case = row_to_case(rows[0])
    assert case is not None
    assert case.id == "q0001-en"


def test_summarize_dataset_counts_languages_groups_and_evidence() -> None:
    rows = [
        _row(
            keep="y",
            id="q1-en",
            item_id="q1",
            question_language="en",
            parallel_group="grp",
            ev2_file="fr/doc.pdf",
            ev2_page="2",
            ev2_quote="Le renard brun rapide saute par-dessus le chien paresseux.",
        ),
        _row(
            keep="y",
            id="q1-fr",
            item_id="q1",
            question_language="fr",
            parallel_group="grp",
            ev2_file="fr/doc.pdf",
            ev2_page="2",
            ev2_quote="Le renard brun rapide saute par-dessus le chien paresseux.",
        ),
        _row(
            keep="y",
            id="u1-en",
            item_id="u1",
            question_language="en",
            parallel_group="",
            answerable="false",
            reference_answer="",
            ev1_file="",
            ev1_page="",
            ev1_quote="",
        ),
    ]
    stats = summarize_dataset(rows_to_cases(rows))
    assert stats.total == 3
    assert stats.by_question_language == {"en": 2, "fr": 1}
    assert stats.by_answerable == {"true": 2, "false": 1}
    assert stats.by_parallel_group == {"(none)": 1, "grp": 2}
    assert stats.by_evidence_languages == {"(none)": 1, "en+fr": 2}
    assert stats.evidence_by_language == {"en": 2, "fr": 2}


# Round trip


def test_roundtrip_draft_rows_csv_to_eval_cases() -> None:
    item = _draft_item()
    evidence = [
        Evidence(file="en/doc.pdf", page=2, quote=item.quote),
        Evidence(
            file="fr/doc.pdf",
            page=2,
            quote="Le renard brun rapide saute par-dessus le chien paresseux.",
        ),
    ]
    rows = draft_item_to_rows(
        "q0001",
        item,
        evidence,
        parallel_group="grp",
        source_preview="Source preview text",
        notes="note",
    )
    for row in rows:
        row["keep"] = "y"
    buffer = io.StringIO()
    write_draft_rows(rows, buffer)
    csv_text = buffer.getvalue()

    parsed_rows = parse_draft_rows(io.StringIO(csv_text))
    cases = rows_to_cases(parsed_rows)
    assert len(cases) == 3
    assert [case.id for case in cases] == ["q0001-en", "q0001-fr", "q0001-zh"]
    assert {case.item_id for case in cases} == {"q0001"}
    assert [case.question for case in cases] == [
        item.question_en,
        item.question_fr,
        item.question_zh,
    ]
    assert all(case.reference_answer == item.reference_answer for case in cases)
    assert all(case.parallel_group == "grp" for case in cases)
    assert all(case.notes == "note" for case in cases)
    assert all(case.answerable is True for case in cases)
    expected_evidence = [
        ("en/doc.pdf", 2, item.quote),
        (
            "fr/doc.pdf",
            2,
            "Le renard brun rapide saute par-dessus le chien paresseux.",
        ),
    ]
    assert all(
        [(ev.file, ev.page, ev.quote) for ev in case.evidence] == expected_evidence
        for case in cases
    )

    jsonl = cases_to_jsonl(cases)
    assert "狐狸在做什么？" in jsonl
    reloaded = [
        EvalCase.model_validate(json.loads(line))
        for line in jsonl.splitlines()
    ]
    assert [case.id for case in reloaded] == [case.id for case in cases]
    assert [len(case.evidence) for case in reloaded] == [2, 2, 2]
