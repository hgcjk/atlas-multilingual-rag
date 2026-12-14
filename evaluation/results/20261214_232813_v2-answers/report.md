# Atlas 评估报告

## 运行信息

| 项目 | 值 |
| --- | --- |
| 时间 | 2026-12-14T23:28:13 |
| Git commit | fcc3fb6 |
| 模型 (LLM) | deepseek-flash |
| 模型 (Embedding) | qwen3.7-text-embedding-flash |
| 模型 (Reranker) | qwen3-rerank |
| Provider 模式 | cloud |
| 知识库 chunk 数 | 1605 |
| 题数 | 123 |
| 标签 | v2-answers |
| 数据集 | ..\..\evaluation\datasets\atlas_v1.jsonl |
| 知识库 | atlas-corpus |
| 运行模式 | answers |
| 实验 | A_dense_only, B_lexical_only, C_hybrid_no_translate, D_hybrid_translate, E_full, F_full_candidates_15 |

## 实验对比

| 实验 | N | Recall@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 |
| --- | --- | --- | --- | --- | --- | --- |
| 无数据 | — | — | — | — | — | — |

## 同语言 vs 跨语言

| 分组 | 实验 | N | Recall@5 | MRR@10 | nDCG@10 |
| --- | --- | --- | --- | --- | --- |
| 无数据 | — | — | — | — | — |

## 矩阵实验 3×3

无矩阵结果。

## 拒答评估

| 类型 | 数量 |
| --- | --- |
| 正确回答 (correct_answer) | 96 |
| 正确拒答 (correct_refusal) | 24 |
| 误拒 (false_refusal) | 3 |
| 误答 (false_answer) | 0 |

| 指标 | 比例 |
| --- | --- |
| 拒答准确率 (refusal_accuracy) | 97.6% |
| 误拒率 (false_refusal_rate) | 3.0% |
| 误答率 (false_answer_rate) | 0.0% |

## 引用准确率

- 平均引用准确率: 0.8437 (n=95)

| 问题语言 | N | 平均引用准确率 |
| --- | --- | --- |
| en | 41 | 0.8906 |
| fr | 41 | 0.8016 |
| zh | 41 | 0.8387 |

## 延迟

| 阶段 | p50 (ms) | p95 (ms) |
| --- | --- | --- |
| 回答 retrieval | 3299.1 | 4480.7 |
| 回答 generation | 1026.6 | 3413.7 |
| 回答 total | 4388.0 | 7118.9 |

- 各实验开始前清空了进程内的查询向量 / 翻译缓存；同一实验内重复的问题会命中缓存。

## 成本估算

| 调用类型 | 次数 |
| --- | --- |
| Embedding 调用 | 0 |
| 翻译 LLM 调用 | 0 |
| Rerank 调用 | 0 |
| 回答 LLM 调用 | 112 |

- 近似 token 统计（BGE tokenizer）：query=3831, document=234470

| 类别 | Token 数 | 单价 (每百万 token) | 估算成本 (CNY) |
| --- | --- | --- | --- |
| Embedding | 0 | 0.1250 | 0.0000 CNY |
| Rerank | 0 | 0.5000 | 0.0000 CNY |
| LLM 输入 | 238301 | 未知 | 未知（仅 token 数） |
| LLM 输出 | 15492 | 未知 | 未知（仅 token 数） |
| 合计（已知部分） | — | — | 0.0000 CNY |

- 缺失单价（仅报告 token 数）: llm_input, llm_output

## 最差的 10 个 case

按 E_full 下 Recall@10 为 0 以及 MRR@10 最低排序。

| # | case_id | 问题 | 期望文件 | 实际前 3 结果（文件:页码） | Recall@10 | MRR@10 |
| --- | --- | --- | --- | --- | --- | --- |
| — | — | 无数据 | — | — | — | — |
