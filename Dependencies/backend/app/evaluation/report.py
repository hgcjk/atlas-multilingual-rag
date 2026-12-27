"""Markdown report rendering and matplotlib charts for evaluation summaries."""

from __future__ import annotations

import io
import math
from collections.abc import Mapping, Sequence
from typing import Any


def _load_pyplot() -> Any:
    """Import pyplot with the non-interactive Agg backend."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _fmt_num(value: Any, digits: int = 4) -> str:
    """Format a numeric value with fixed digits, or an em dash when missing."""
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(number):
        return "—"
    return f"{number:.{digits}f}"


def _fmt_pct(value: Any, digits: int = 1) -> str:
    """Format a 0..1 ratio as a percentage."""
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(number):
        return "—"
    return f"{number * 100.0:.{digits}f}%"


def _fmt_ms(value: Any) -> str:
    """Format a millisecond latency."""
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(number):
        return "—"
    return f"{number:.1f}"


def _fmt_metric_ci(metric: Any) -> str:
    """Format a metric mean with its bootstrap 95% confidence interval."""
    if not isinstance(metric, Mapping):
        return "—"
    mean_value = metric.get("mean")
    if mean_value is None:
        return "—"
    low = metric.get("ci_low")
    high = metric.get("ci_high")
    if low is None or high is None:
        return _fmt_num(mean_value)
    return f"{_fmt_num(mean_value)} [{_fmt_num(low)}, {_fmt_num(high)}]"


def _escape_cell(value: Any) -> str:
    """Escape a table cell so pipes and newlines do not break markdown."""
    text = "" if value is None else str(value)
    text = text.replace("\r", " ").replace("\n", " ").replace("|", "\\|")
    stripped = text.strip()
    return stripped or "—"


def _table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    """Build markdown table lines."""
    lines = [
        "| " + " | ".join(_escape_cell(header) for header in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        cells = list(row)
        if len(cells) < len(headers):
            cells.extend([""] * (len(headers) - len(cells)))
        lines.append(
            "| " + " | ".join(_escape_cell(cell) for cell in cells[: len(headers)]) + " |"
        )
    return lines


def _render_run_info(summary: Mapping[str, Any], meta: Mapping[str, Any]) -> list[str]:
    """Render the run metadata section."""
    models = meta.get("models")
    if not isinstance(models, Mapping):
        models = {}
    timestamp = (
        meta.get("timestamp")
        or meta.get("time")
        or meta.get("created_at")
        or "—"
    )
    git_commit = meta.get("git_commit", meta.get("commit"))
    git_text = str(git_commit) if git_commit else "null"
    llm_model = models.get("llm") or meta.get("llm_model") or "—"
    embedding_model = (
        models.get("embedding") or meta.get("embedding_model") or "—"
    )
    reranker_model = (
        models.get("reranker") or meta.get("reranker_model") or "—"
    )
    provider_mode = (
        models.get("provider_mode") or meta.get("provider_mode") or "—"
    )
    chunk_count = meta.get("chunk_count", meta.get("chunks", "—"))
    case_count = meta.get("case_count", meta.get("num_cases"))
    if case_count is None:
        case_count = (summary.get("counts") or {}).get("cases", "—")
    rows: list[list[Any]] = [
        ["时间", timestamp],
        ["Git commit", git_text],
        ["模型 (LLM)", llm_model],
        ["模型 (Embedding)", embedding_model],
        ["模型 (Reranker)", reranker_model],
        ["Provider 模式", provider_mode],
        ["知识库 chunk 数", chunk_count],
        ["题数", case_count],
    ]
    for key, label in (
        ("label", "标签"),
        ("dataset", "数据集"),
        ("workspace_name", "知识库"),
        ("modes", "运行模式"),
        ("experiments", "实验"),
    ):
        value = meta.get(key)
        if value:
            if isinstance(value, (list, tuple)):
                value = ", ".join(str(item) for item in value)
            rows.append([label, value])
    return ["## 运行信息", "", *_table(["项目", "值"], rows), ""]


def _render_experiment_table(summary: Mapping[str, Any]) -> list[str]:
    """Render the main experiment comparison table."""
    experiments = summary.get("experiments") or {}
    rows: list[list[Any]] = []
    if isinstance(experiments, Mapping):
        for name, data in experiments.items():
            if not isinstance(data, Mapping):
                continue
            metrics = data.get("metrics") or {}
            n_valid = data.get("n_valid", data.get("n", 0))
            errors = data.get("n_errors", 0) or 0
            n_text = str(n_valid)
            if errors:
                n_text += f" (+{errors} err)"
            rows.append(
                [
                    name,
                    n_text,
                    _fmt_metric_ci(metrics.get("recall@1")),
                    _fmt_metric_ci(metrics.get("recall@5")),
                    _fmt_metric_ci(metrics.get("recall@10")),
                    _fmt_metric_ci(metrics.get("evidence_recall@5")),
                    _fmt_metric_ci(metrics.get("mrr@10")),
                    _fmt_metric_ci(metrics.get("ndcg@10")),
                ]
            )
    if not rows:
        rows.append(["无数据", "—", "—", "—", "—", "—", "—", "—"])
    headers = [
        "实验",
        "N",
        "Hit@1",
        "Hit@5",
        "Hit@10",
        "Evidence Recall@5",
        "MRR@10",
        "nDCG@10",
    ]
    note = (
        "Hit@k：前 k 条里至少有一条相关；Evidence Recall@5：标准证据被前 5 条覆盖的比例。"
        "方括号为 95% 区间，按题（item）整组重采样，因为同一题的多个语言版本不独立。"
    )
    return ["## 实验对比", "", note, "", *_table(headers, rows), ""]


def _render_language_groups(summary: Mapping[str, Any]) -> list[str]:
    """Render the same-language vs cross-lingual comparison table."""
    groups = summary.get("groups") or {}
    rows: list[list[Any]] = []
    for group_key, label in (
        ("same_language", "同语言"),
        ("cross_lingual", "跨语言"),
    ):
        group_data = groups.get(group_key) if isinstance(groups, Mapping) else {}
        if not isinstance(group_data, Mapping):
            continue
        for name, data in group_data.items():
            if not isinstance(data, Mapping):
                continue
            metrics = data.get("metrics") or {}
            rows.append(
                [
                    label,
                    name,
                    data.get("n_valid", data.get("n", 0)),
                    _fmt_metric_ci(metrics.get("recall@5")),
                    _fmt_metric_ci(metrics.get("mrr@10")),
                    _fmt_metric_ci(metrics.get("ndcg@10")),
                ]
            )
    if not rows:
        rows.append(["无数据", "—", "—", "—", "—", "—"])
    headers = ["分组", "实验", "N", "Hit@5", "MRR@10", "nDCG@10"]
    return ["## 同语言 vs 跨语言", "", *_table(headers, rows), ""]


def _render_matrix(summary: Mapping[str, Any]) -> list[str]:
    """Render one 3x3 matrix table per matrix experiment."""
    matrix = summary.get("matrix") or {}
    lines = ["## 矩阵实验 3×3", ""]
    if not isinstance(matrix, Mapping) or not matrix:
        lines.extend(["无矩阵结果。", ""])
        return lines
    for experiment, data in matrix.items():
        lines.extend([f"### {experiment}", ""])
        if not isinstance(data, Mapping):
            lines.extend(["无矩阵结果。", ""])
            continue
        question_languages = list(data.get("languages") or [])
        doc_languages = list(data.get("doc_languages") or [])
        if not question_languages or not doc_languages:
            lines.extend(["无矩阵结果。", ""])
            continue
        table = data.get("table") or {}
        headers = ["问题语言 \\ 文档语言", *[str(lang) for lang in doc_languages]]
        rows: list[list[Any]] = []
        for question_language in question_languages:
            row: list[Any] = [str(question_language)]
            row_table = table.get(question_language) or {}
            for doc_language in doc_languages:
                cell = row_table.get(doc_language) or {}
                recall = cell.get("recall@5")
                mrr = cell.get("mrr@10")
                if recall is None and mrr is None:
                    row.append("—")
                else:
                    row.append(
                        f"Hit@5={_fmt_num(recall, 3)} / MRR={_fmt_num(mrr, 3)} "
                        f"(n={cell.get('n', 0)})"
                    )
            rows.append(row)
        lines.extend(_table(headers, rows))
        lines.append("")
    return lines


def _render_answers(summary: Mapping[str, Any]) -> list[str]:
    """Render refusal confusion, rates and citation accuracy."""
    answers = summary.get("answers") or {}
    confusion = answers.get("refusal_confusion") or {}
    lines = ["## 拒答评估", ""]
    count_rows = [
        ["作答，未检查对错 (correct_answer)", confusion.get("correct_answer", 0)],
        ["正确拒答 (correct_refusal)", confusion.get("correct_refusal", 0)],
        ["误拒 (false_refusal)", confusion.get("false_refusal", 0)],
        ["误答 (false_answer)", confusion.get("false_answer", 0)],
    ]
    lines.extend(_table(["类型", "数量"], count_rows))
    lines.append("")
    rate_rows = [
        ["拒答准确率 (refusal_accuracy)", _fmt_pct(confusion.get("refusal_accuracy"))],
        ["误拒率 (false_refusal_rate)", _fmt_pct(confusion.get("false_refusal_rate"))],
        ["误答率 (false_answer_rate)", _fmt_pct(confusion.get("false_answer_rate"))],
    ]
    lines.extend(_table(["指标", "比例"], rate_rows))
    lines.append("")

    citation = answers.get("citation_accuracy") or {}
    lines.extend(["## 引用准确率", ""])
    lines.append(
        f"- 平均引用准确率: {_fmt_num(citation.get('mean'))} "
        f"(n={citation.get('n', 0)})"
    )
    coverage = answers.get("citation_coverage") or {}
    if coverage:
        lines.append(
            f"- 带引用的回答: {coverage.get('with_citations', 0)} / "
            f"{coverage.get('answered', 0)}（没有引用的回答不计入上面的准确率）"
        )
    language_rows: list[list[Any]] = []
    language_data = answers.get("by_question_language") or {}
    if isinstance(language_data, Mapping):
        for language, data in language_data.items():
            if not isinstance(data, Mapping):
                continue
            language_rows.append(
                [
                    language,
                    data.get("n", 0),
                    _fmt_num(data.get("citation_accuracy_mean")),
                ]
            )
    if language_rows:
        lines.append("")
        lines.extend(
            _table(["问题语言", "N", "平均引用准确率"], language_rows)
        )
    lines.append("")
    return lines


def _append_timing_rows(
    rows: list[list[Any]],
    prefix: str,
    timing: Any,
) -> None:
    """Append p50/p95 rows for every timing step in one section."""
    if not isinstance(timing, Mapping):
        return
    p50 = timing.get("p50") or {}
    p95 = timing.get("p95") or {}
    keys: list[str] = []
    if isinstance(p50, Mapping):
        keys.extend(str(key) for key in p50)
    if isinstance(p95, Mapping):
        for key in p95:
            if str(key) not in keys:
                keys.append(str(key))
    for key in keys:
        rows.append(
            [
                f"{prefix} {key}",
                _fmt_ms(p50.get(key) if isinstance(p50, Mapping) else None),
                _fmt_ms(p95.get(key) if isinstance(p95, Mapping) else None),
            ]
        )


def _render_latency(
    summary: Mapping[str, Any],
    meta: Mapping[str, Any] | None = None,
) -> list[str]:
    """Render the latency p50/p95 table and its cache note."""
    latency = summary.get("latency") or {}
    rows: list[list[Any]] = []
    _append_timing_rows(rows, "检索", latency.get("retrieval"))
    _append_timing_rows(rows, "回答", latency.get("answers"))
    by_experiment = latency.get("by_experiment") or {}
    if isinstance(by_experiment, Mapping):
        for experiment, data in by_experiment.items():
            if not isinstance(data, Mapping):
                continue
            rows.append(
                [
                    f"检索 {experiment} total",
                    _fmt_ms(data.get("p50_total_ms")),
                    _fmt_ms(data.get("p95_total_ms")),
                ]
            )
    if not rows:
        rows.append(["无数据", "—", "—"])
    cold_cache = True
    if isinstance(meta, Mapping) and "cold_cache" in meta:
        cold_cache = bool(meta.get("cold_cache"))
    if cold_cache:
        cache_note = (
            "各实验开始前清空了进程内的查询向量 / 翻译缓存；"
            "同一实验内重复的问题会命中缓存。"
        )
    else:
        cache_note = (
            "未在实验开始前清空进程内的查询向量 / 翻译缓存；"
            "各实验之间会共享缓存，延迟可能被低估。"
        )
    return [
        "## 延迟",
        "",
        *_table(["阶段", "p50 (ms)", "p95 (ms)"], rows),
        "",
        f"- {cache_note}",
        "",
    ]


def _render_cost(summary: Mapping[str, Any]) -> list[str]:
    """Render call counts, token counts and cost estimates."""
    cost = summary.get("cost") or {}
    calls = cost.get("calls") or {}
    tokens = cost.get("tokens") or {}
    prices = cost.get("pricing") or {}
    costs = cost.get("costs") or {}
    currency = str(cost.get("currency") or "CNY")
    lines = ["## 成本估算", ""]
    call_rows = [
        ["Embedding 调用", calls.get("embedding", 0)],
        ["翻译 LLM 调用", calls.get("translation_llm", 0)],
        ["Rerank 调用", calls.get("rerank", 0)],
        ["回答 LLM 调用", calls.get("answer_llm", 0)],
    ]
    lines.extend(_table(["调用类型", "次数"], call_rows))
    lines.append("")
    lines.append(
        "- 近似 token 统计（BGE tokenizer）："
        f"query={tokens.get('query', 0)}, document={tokens.get('document', 0)}"
    )
    lines.append("")
    token_rows: list[list[Any]] = []
    for key, label in (
        ("embedding", "Embedding"),
        ("rerank", "Rerank"),
        ("llm_input", "LLM 输入"),
        ("llm_output", "LLM 输出"),
    ):
        price = prices.get(key) if isinstance(prices, Mapping) else None
        token_count = tokens.get(key, 0)
        if price is None:
            price_text = "未知"
            cost_text = "未知（仅 token 数）"
        else:
            price_text = _fmt_num(price)
            cost_text = f"{_fmt_num(costs.get(key))} {currency}"
        token_rows.append([label, token_count, price_text, cost_text])
    total = costs.get("total") if isinstance(costs, Mapping) else None
    total_text = (
        "未知（仅 token 数）" if total is None else f"{_fmt_num(total)} {currency}"
    )
    token_rows.append(["合计（已知部分）", "", "", total_text])
    lines.extend(
        _table(
            ["类别", "Token 数", "单价 (每百万 token)", f"估算成本 ({currency})"],
            token_rows,
        )
    )
    missing = cost.get("missing_prices") or []
    if missing:
        lines.append("")
        lines.append(
            "- 缺失单价（仅报告 token 数）: "
            + ", ".join(str(item) for item in missing)
        )
    lines.append("")
    return lines


def _render_worst_cases(summary: Mapping[str, Any]) -> list[str]:
    """Render the worst cases table under the main experiment."""
    worst = summary.get("worst_cases") or []
    lines = [
        "## 最差的 10 个 case",
        "",
        "按 E_full 下 Hit@10 为 0 以及 MRR@10 最低排序。",
        "",
    ]
    rows: list[list[Any]] = []
    for index, case in enumerate(worst, start=1):
        if not isinstance(case, Mapping):
            continue
        expected = ", ".join(str(item) for item in case.get("expected_files") or [])
        top_hits = case.get("top_hits") or []
        actual = ", ".join(
            f"{hit.get('filename')}:{hit.get('page')}"
            for hit in top_hits
            if isinstance(hit, Mapping)
        )
        rows.append(
            [
                index,
                case.get("case_id") or "—",
                case.get("question") or "—",
                expected or "—",
                actual or "（无结果）",
                _fmt_num(case.get("recall@10"), 3),
                _fmt_num(case.get("mrr@10"), 3),
            ]
        )
    if not rows:
        rows.append(["—", "—", "无数据", "—", "—", "—", "—"])
    headers = [
        "#",
        "case_id",
        "问题",
        "期望文件",
        "实际前 3 结果（文件:页码）",
        "Hit@10",
        "MRR@10",
    ]
    lines.extend(_table(headers, rows))
    lines.append("")
    return lines


def render_markdown(summary: dict[str, Any], meta: dict[str, Any]) -> str:
    """Render the full evaluation report as Markdown."""
    lines: list[str] = ["# Atlas 评估报告", ""]
    lines.extend(_render_run_info(summary, meta))
    lines.extend(_render_experiment_table(summary))
    lines.extend(_render_language_groups(summary))
    lines.extend(_render_matrix(summary))
    lines.extend(_render_answers(summary))
    lines.extend(_render_latency(summary, meta))
    lines.extend(_render_cost(summary))
    lines.extend(_render_worst_cases(summary))
    return "\n".join(lines).rstrip() + "\n"


def _figure_png(plt: Any, fig: Any) -> bytes:
    """Serialize a matplotlib figure to PNG bytes and close it."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    return buffer.getvalue()


def chart_experiments(summary: dict[str, Any]) -> bytes:
    """Return a grouped bar chart PNG comparing Hit@5 and MRR@10."""
    plt = _load_pyplot()
    experiments = summary.get("experiments") or {}
    names = list(experiments) if isinstance(experiments, Mapping) else []
    recall_values: list[float] = []
    mrr_values: list[float] = []
    for name in names:
        data = experiments.get(name) if isinstance(experiments, Mapping) else {}
        metrics = data.get("metrics") if isinstance(data, Mapping) else {}
        recall = (metrics or {}).get("recall@5") or {}
        mrr = (metrics or {}).get("mrr@10") or {}
        recall_mean = recall.get("mean") if isinstance(recall, Mapping) else None
        mrr_mean = mrr.get("mean") if isinstance(mrr, Mapping) else None
        recall_values.append(float(recall_mean or 0.0))
        mrr_values.append(float(mrr_mean or 0.0))

    fig, ax = plt.subplots(figsize=(max(6.0, len(names) * 1.3 + 2.0), 4.2))
    if names:
        positions = list(range(len(names)))
        width = 0.35
        ax.bar(
            [pos - width / 2 for pos in positions],
            recall_values,
            width,
            label="Hit@5",
        )
        ax.bar(
            [pos + width / 2 for pos in positions],
            mrr_values,
            width,
            label="MRR@10",
        )
        ax.set_xticks(positions, names, rotation=20, ha="right")
        ax.set_ylim(0.0, 1.05)
        ax.legend()
    else:
        ax.text(0.5, 0.5, "No data", ha="center", va="center")
        ax.set_xticks([])
        ax.set_yticks([])
    ax.set_ylabel("Score")
    ax.set_title("Retrieval experiments: Hit@5 / MRR@10")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return _figure_png(plt, fig)


def chart_matrix(summary: dict[str, Any], experiment: str) -> bytes:
    """Return a 3x3 heatmap PNG for one matrix experiment."""
    plt = _load_pyplot()
    matrix = summary.get("matrix") or {}
    data = matrix.get(experiment) if isinstance(matrix, Mapping) else None
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    if not isinstance(data, Mapping):
        ax.text(0.5, 0.5, "No data", ha="center", va="center")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"Matrix experiment: {experiment} (no data)")
        fig.tight_layout()
        return _figure_png(plt, fig)

    question_languages = [str(item) for item in data.get("languages") or []]
    doc_languages = [str(item) for item in data.get("doc_languages") or []]
    table = data.get("table") or {}
    if not question_languages or not doc_languages:
        ax.text(0.5, 0.5, "No data", ha="center", va="center")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"Matrix experiment: {experiment} (no data)")
        fig.tight_layout()
        return _figure_png(plt, fig)

    values: list[list[float]] = []
    labels: list[list[str]] = []
    for question_language in question_languages:
        value_row: list[float] = []
        label_row: list[str] = []
        row_table = table.get(question_language) or {}
        for doc_language in doc_languages:
            cell = row_table.get(doc_language) or {}
            recall = cell.get("recall@5")
            mrr = cell.get("mrr@10")
            if recall is None:
                value_row.append(0.0)
                label_row.append("—")
            else:
                value_row.append(float(recall))
                label_row.append(
                    f"Hit@5={_fmt_num(recall, 2)}\nMRR={_fmt_num(mrr, 2)}"
                )
        values.append(value_row)
        labels.append(label_row)

    image = ax.imshow(values, cmap="YlGnBu", vmin=0.0, vmax=1.0)
    ax.set_xticks(
        list(range(len(doc_languages))),
        doc_languages,
    )
    ax.set_yticks(
        list(range(len(question_languages))),
        question_languages,
    )
    for row_index in range(len(question_languages)):
        for col_index in range(len(doc_languages)):
            ax.text(
                col_index,
                row_index,
                labels[row_index][col_index],
                ha="center",
                va="center",
                fontsize=10,
                color="black",
            )
    ax.set_xlabel("Document language")
    ax.set_ylabel("Question language")
    ax.set_title(f"Matrix experiment: {experiment} (Hit@5)")
    fig.colorbar(image, ax=ax, label="Hit@5")
    fig.tight_layout()
    return _figure_png(plt, fig)


def chart_latency(summary: dict[str, Any]) -> bytes:
    """Return a bar chart PNG of retrieval p50/p95 latency per experiment."""
    plt = _load_pyplot()
    latency = summary.get("latency") or {}
    by_experiment = latency.get("by_experiment") or {}
    names: list[str] = []
    p50_values: list[float] = []
    p95_values: list[float] = []
    if isinstance(by_experiment, Mapping) and by_experiment:
        for name, data in by_experiment.items():
            names.append(str(name))
            p50_value = data.get("p50_total_ms") if isinstance(data, Mapping) else None
            p95_value = data.get("p95_total_ms") if isinstance(data, Mapping) else None
            p50_values.append(float(p50_value or 0.0))
            p95_values.append(float(p95_value or 0.0))
    else:
        retrieval = latency.get("retrieval") or {}
        p50_value = (
            retrieval.get("p50_total_ms") if isinstance(retrieval, Mapping) else None
        )
        p95_value = (
            retrieval.get("p95_total_ms") if isinstance(retrieval, Mapping) else None
        )
        names.append("all")
        p50_values.append(float(p50_value or 0.0))
        p95_values.append(float(p95_value or 0.0))

    fig, ax = plt.subplots(figsize=(max(6.0, len(names) * 1.3 + 2.0), 4.2))
    positions = list(range(len(names)))
    width = 0.35
    ax.bar(
        [pos - width / 2 for pos in positions],
        p50_values,
        width,
        label="p50",
    )
    ax.bar(
        [pos + width / 2 for pos in positions],
        p95_values,
        width,
        label="p95",
    )
    ax.set_xticks(positions, names, rotation=20, ha="right")
    ax.set_ylabel("Latency (ms)")
    ax.set_title("Retrieval latency: p50 / p95")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return _figure_png(plt, fig)
