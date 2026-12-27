"""Answer judge: prompt, client, aggregation, review sheet, end-to-end script (no network)."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import httpx
import pytest

from app.core.config import Settings
from app.evaluation.dataset import EvalCase
from app.evaluation.judge import (
    Judge,
    agreement,
    build_messages,
    pick_review_sample,
    summarize_verdicts,
)
from app.providers.cloud import _HTTPClient
from scripts import judge_answers

GOOD = '{"correctness": "correct", "support": "full", "reason": "ok"}'


def make_case(case_id: str = "q1-en") -> EvalCase:
    return EvalCase.model_validate(
        {
            "id": case_id,
            "item_id": case_id.split("-")[0],
            "question": "When is the resit session?",
            "question_language": case_id.split("-")[1],
            "reference_answer": "In June.",
            "evidence": [{"file": "a.pdf", "page": 1, "quote": "The resit session is in June."}],
        }
    )


def make_judge(replies: list[str], seen: list[dict]) -> Judge:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": replies.pop(0)}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10},
            },
        )

    http = _HTTPClient("https://x/v1", "k", 5, 0, 0, httpx.MockTransport(handler))
    return Judge(http, "judge-model")


def record(item: int, language: str, correctness: str = "correct", support: str = "full") -> dict:
    return {
        "case_id": f"q{item}-{language}",
        "item_id": f"q{item}",
        "question_language": language,
        "correctness": correctness,
        "support": support,
    }


async def test_judge_sends_evidence_and_retries_invalid_reply_once() -> None:
    seen: list[dict] = []
    judge = make_judge(["not json", GOOD], seen)
    messages = build_messages(make_case(), "In June [1].", [(1, "Full chunk text.")])
    verdict, usage = await judge.grade(messages)
    assert (verdict.correctness, verdict.support) == ("correct", "full")
    assert usage == {"input_tokens": 200, "output_tokens": 20}
    assert seen[0]["enable_thinking"] is False and seen[0]["temperature"] == 0
    prompt = seen[0]["messages"][1]["content"]
    for text in ("In June.", "The resit session is in June.", "Full chunk text."):
        assert text in prompt

    with pytest.raises(ValueError):
        await make_judge(["bad", '{"correctness": "maybe"}'], []).grade(messages)


def test_summary_keeps_wrong_refusals_visible() -> None:
    records = [record(1, "en"), record(1, "fr"), record(2, "en", "partial", "partial")]
    summary = summarize_verdicts(records, n_answerable=4)
    assert summary["correct_of_answered"]["rate"] == pytest.approx(2 / 3)
    assert summary["correct_of_answered"]["n_items"] == 2
    assert summary["correct_of_all_answerable"] == pytest.approx(0.5)
    assert summary["counts"]["support"] == {"full": 2, "partial": 1, "none": 0}
    assert summary["by_question_language"]["en"] == {"n": 2, "correct": 1, "fully_supported": 1}


def test_review_sample_is_balanced_and_covers_different_items() -> None:
    records = [record(i, lang) for i in range(10) for lang in ("en", "fr", "zh")]
    sample = pick_review_sample(records, 9)
    assert [r["question_language"] for r in sample].count("zh") == 3
    assert len({r["item_id"] for r in sample}) == 9
    assert sample == pick_review_sample(records, 9)
    assert len(pick_review_sample(records, 100)) == 30


def test_agreement_lists_disagreements() -> None:
    records = [record(1, "en"), record(2, "en", "incorrect")]
    human = {"q1-en": {"correctness": "correct"}, "q2-en": {"correctness": "partial"}}
    result = agreement(human, records)
    assert result["correctness"]["rate"] == 0.5
    assert result["correctness"]["disagreements"][0]["case_id"] == "q2-en"
    assert result["support"]["rate"] is None


def test_judge_must_differ_from_answer_model() -> None:
    settings = Settings(_env_file=None, embedding_api_key="k", llm_model="m", judge_model="m")
    with pytest.raises(ValueError, match="must not be the model"):
        judge_answers.build_judge(settings)


@pytest.mark.parametrize("encoding,delimiter", [("utf-8-sig", ","), ("gb18030", ";")])
def test_review_sheet_survives_excel(tmp_path: Path, encoding: str, delimiter: str) -> None:
    rows = [{**record(1, "zh"), "question": "补考，何时？", "answer": "六月\n[1]"}]
    path = tmp_path / "human_review.csv"
    judge_answers.write_review(path, rows)
    text = path.read_bytes().decode("utf-8-sig")
    assert "correct" not in text.split("\n", 1)[1]  # the judge's verdict is not shown
    header, body = text.split("\r\n", 1)
    body = body.replace("q1-zh,,,", "q1-zh,Correct ,full,", 1)
    if delimiter == ";":
        header, body = header.replace(",", ";"), body.replace(",", ";")
    path.write_bytes(f"{header}\r\n{body}".encode(encoding))
    expected = {"q1-zh": {"correctness": "correct", "support": "full"}}
    assert judge_answers.read_review(path) == expected
    path.write_bytes(path.read_bytes().replace(b"Correct ", b"yes"))
    with pytest.raises(ValueError, match="q1-zh"):
        judge_answers.read_review(path)


def test_script_grades_a_run_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run = tmp_path / "20270101_000000_v3"
    run.mkdir()
    chunk = str(uuid4())
    base = {"item_id": "q1", "question": "Q?", "error": None}
    rows = [
        {**base, "case_id": "q1-en", "question_language": "en", "answerable": True,
         "answered": True, "answer": "June [1]", "citations": [{"index": 1, "chunk_id": chunk}]},
        {**base, "case_id": "q1-fr", "question_language": "fr", "answerable": True,
         "answered": False, "answer": "", "citations": []},
    ]
    answers = run / "records_answers.jsonl"
    answers.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    seen: list[dict] = []
    monkeypatch.setattr(judge_answers, "load_dataset", lambda _: [make_case("q1-en")])
    monkeypatch.setattr(judge_answers, "load_chunk_texts", lambda _: {chunk: "Full text"})
    monkeypatch.setattr(judge_answers, "build_judge", lambda _: make_judge([GOOD], seen))
    monkeypatch.setattr(
        judge_answers, "resolve_run", lambda value: run if value == "latest" else tmp_path
    )
    assert judge_answers.main(["--run", "latest"]) == 0
    assert len(seen) == 1  # only the answered case is paid for
    summary = json.loads((run / "judge.json").read_text("utf-8"))
    assert summary["correct_of_all_answerable"] == 0.5
    assert judge_answers.main(["--run", "latest"]) == 1  # not graded twice by accident
    assert "already graded" in capsys.readouterr().out

    review = run / "human_review.csv"
    review.write_bytes(review.read_bytes().replace(b"q1-en,,,", b"q1-en,partial,full,"))
    assert judge_answers.main(["--run", "latest", "--agreement"]) == 0
    summary = json.loads((run / "judge.json").read_text("utf-8"))
    assert summary["human_agreement"]["correctness"]["rate"] == 0.0
    assert summary["human_agreement"]["support"]["rate"] == 1.0

    rows[0]["error"] = "HTTP 402"
    answers.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    assert judge_answers.main(["--run", "latest", "--force"]) == 1


def test_silent_fallbacks_are_reported() -> None:
    from scripts.run_eval import degraded_cases

    records = [
        {"case_id": "a", "experiment": "F", "warnings": ["rerank failed: HTTP 402"]},
        {"case_id": "b", "experiment": "F", "error": "ProviderError: x"},
        {"case_id": "c", "experiment": "F", "warnings": ["translation to fr looks wrong"]},
        {"case_id": "d", "experiment": "F"},
    ]
    assert [line.split(" ")[0] for line in degraded_cases(records)] == ["a", "b"]


def test_real_experiment_config_evaluates_the_default_settings() -> None:
    from app.evaluation.runner import load_experiments
    from app.retrieval.models import SearchOptions

    config = judge_answers.ROOT / "evaluation" / "configs" / "experiments.json"
    _, experiments, matrix, answer = load_experiments(config)
    assert answer in matrix
    default = SearchOptions()
    chosen = experiments[answer]
    for field in ("candidate_k", "use_dense", "use_lexical", "translate_query", "rerank"):
        assert getattr(chosen, field) == getattr(default, field)
