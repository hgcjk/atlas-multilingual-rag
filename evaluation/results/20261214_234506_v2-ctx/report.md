# Atlas 评估报告

## 运行信息

| 项目 | 值 |
| --- | --- |
| 时间 | 2026-12-14T23:45:06 |
| Git commit | fcc3fb6 |
| 模型 (LLM) | deepseek-flash |
| 模型 (Embedding) | qwen3.7-text-embedding-flash |
| 模型 (Reranker) | qwen3-rerank |
| Provider 模式 | cloud |
| 知识库 chunk 数 | 1605 |
| 题数 | 123 |
| 标签 | v2-ctx |
| 数据集 | ..\..\evaluation\datasets\atlas_v1.jsonl |
| 知识库 | atlas-corpus-ctx |
| 运行模式 | retrieval, matrix |
| 实验 | A_dense_only, D_hybrid_translate, E_full |

## 实验对比

| 实验 | N | Recall@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 |
| --- | --- | --- | --- | --- | --- | --- |
| A_dense_only | 99 | 0.6566 [0.5657, 0.7475] | 0.8990 [0.8283, 0.9596] | 0.9394 [0.8889, 0.9798] | 0.7636 [0.6926, 0.8261] | 0.7399 [0.6785, 0.7991] |
| D_hybrid_translate | 99 | 0.7576 [0.6768, 0.8283] | 0.9596 [0.9192, 0.9899] | 0.9697 [0.9394, 1.0000] | 0.8460 [0.7879, 0.8965] | 0.8262 [0.7783, 0.8724] |
| E_full | 99 | 0.9091 [0.8485, 0.9596] | 0.9899 [0.9697, 1.0000] | 0.9899 [0.9697, 1.0000] | 0.9436 [0.9049, 0.9773] | 0.8903 [0.8507, 0.9244] |

## 同语言 vs 跨语言

| 分组 | 实验 | N | Recall@5 | MRR@10 | nDCG@10 |
| --- | --- | --- | --- | --- | --- |
| 同语言 | A_dense_only | 65 | 0.9077 [0.8308, 0.9692] | 0.7471 [0.6673, 0.8253] | 0.7039 [0.6341, 0.7748] |
| 同语言 | D_hybrid_translate | 65 | 0.9538 [0.9077, 1.0000] | 0.8513 [0.7795, 0.9192] | 0.8094 [0.7484, 0.8681] |
| 同语言 | E_full | 65 | 0.9846 [0.9538, 1.0000] | 0.9513 [0.9051, 0.9923] | 0.8674 [0.8167, 0.9134] |
| 跨语言 | A_dense_only | 34 | 0.8824 [0.7647, 0.9706] | 0.7951 [0.6735, 0.9030] | 0.8087 [0.7009, 0.8987] |
| 跨语言 | D_hybrid_translate | 34 | 0.9706 [0.9118, 1.0000] | 0.8358 [0.7377, 0.9240] | 0.8584 [0.7859, 0.9224] |
| 跨语言 | E_full | 34 | 1.0000 [1.0000, 1.0000] | 0.9289 [0.8578, 0.9853] | 0.9339 [0.8756, 0.9833] |

## 矩阵实验 3×3

### A_dense_only

| 问题语言 \ 文档语言 | en | fr | zh |
| --- | --- | --- | --- |
| en | R@5=0.889 / MRR=0.783 (n=18) | R@5=0.778 / MRR=0.544 (n=18) | R@5=0.857 / MRR=0.760 (n=14) |
| fr | R@5=0.889 / MRR=0.775 (n=18) | R@5=0.833 / MRR=0.621 (n=18) | R@5=0.929 / MRR=0.810 (n=14) |
| zh | R@5=0.889 / MRR=0.677 (n=18) | R@5=0.778 / MRR=0.585 (n=18) | R@5=0.929 / MRR=0.824 (n=14) |

### D_hybrid_translate

| 问题语言 \ 文档语言 | en | fr | zh |
| --- | --- | --- | --- |
| en | R@5=0.944 / MRR=0.878 (n=18) | R@5=0.833 / MRR=0.726 (n=18) | R@5=0.929 / MRR=0.839 (n=14) |
| fr | R@5=0.944 / MRR=0.822 (n=18) | R@5=0.889 / MRR=0.792 (n=18) | R@5=0.929 / MRR=0.839 (n=14) |
| zh | R@5=0.944 / MRR=0.833 (n=18) | R@5=0.889 / MRR=0.726 (n=18) | R@5=0.929 / MRR=0.821 (n=14) |

### E_full

| 问题语言 \ 文档语言 | en | fr | zh |
| --- | --- | --- | --- |
| en | R@5=1.000 / MRR=1.000 (n=18) | R@5=0.944 / MRR=0.944 (n=18) | R@5=0.929 / MRR=0.929 (n=14) |
| fr | R@5=1.000 / MRR=0.972 (n=18) | R@5=0.944 / MRR=0.917 (n=18) | R@5=1.000 / MRR=0.964 (n=14) |
| zh | R@5=1.000 / MRR=0.935 (n=18) | R@5=0.944 / MRR=0.852 (n=18) | R@5=1.000 / MRR=1.000 (n=14) |

## 拒答评估

| 类型 | 数量 |
| --- | --- |
| 正确回答 (correct_answer) | 0 |
| 正确拒答 (correct_refusal) | 0 |
| 误拒 (false_refusal) | 0 |
| 误答 (false_answer) | 0 |

| 指标 | 比例 |
| --- | --- |
| 拒答准确率 (refusal_accuracy) | — |
| 误拒率 (false_refusal_rate) | — |
| 误答率 (false_answer_rate) | — |

## 引用准确率

- 平均引用准确率: — (n=0)

## 延迟

| 阶段 | p50 (ms) | p95 (ms) |
| --- | --- | --- |
| 检索 embed | 1178.3 | 1283.0 |
| 检索 dense | 16.1 | 29.6 |
| 检索 total | 1359.1 | 3549.8 |
| 检索 translate | 1131.5 | 1992.2 |
| 检索 lexical | 1266.0 | 2094.8 |
| 检索 rerank | 1944.8 | 2159.7 |
| 回答 retrieval | — | — |
| 回答 generation | — | — |
| 回答 total | — | — |
| 检索 A_dense_only total | 1241.8 | 1380.6 |
| 检索 D_hybrid_translate total | 1293.4 | 2223.2 |
| 检索 E_full total | 3281.7 | 3943.7 |

- 各实验开始前清空了进程内的查询向量 / 翻译缓存；同一实验内重复的问题会命中缓存。

## 成本估算

| 调用类型 | 次数 |
| --- | --- |
| Embedding 调用 | 747 |
| 翻译 LLM 调用 | 398 |
| Rerank 调用 | 249 |
| 回答 LLM 调用 | 0 |

- 近似 token 统计（BGE tokenizer）：query=25581, document=2632227

| 类别 | Token 数 | 单价 (每百万 token) | 估算成本 (CNY) |
| --- | --- | --- | --- |
| Embedding | 25581 | 0.1250 | 0.0032 CNY |
| Rerank | 2888037 | 0.5000 | 1.4440 CNY |
| LLM 输入 | 13550 | 未知 | 未知（仅 token 数） |
| LLM 输出 | 20934 | 未知 | 未知（仅 token 数） |
| 合计（已知部分） | — | — | 1.4472 CNY |

- 缺失单价（仅报告 token 数）: llm_input, llm_output

## 最差的 10 个 case

按 E_full 下 Recall@10 为 0 以及 MRR@10 最低排序。

| # | case_id | 问题 | 期望文件 | 实际前 3 结果（文件:页码） | Recall@10 | MRR@10 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | q0007-zh | 根据联合国教科文组织《人工智能伦理问题建议书》，在使用数据时必须尊重哪两项原则？ | en/381137eng.pdf, fr/381137fre.pdf, zh/381137chi.pdf | zh/381137chi.pdf:14, zh/381137chi.pdf:21, zh/381137chi.pdf:5 | 0.000 | 0.000 |
| 2 | q0020-en | Under France's Loi Climat et résilience, under what condition are domestic flights restricted? | fr/loi_climat_resilience_dossier_presse_2021.pdf | fr/loi_climat_resilience_dossier_presse_2021.pdf:29, fr/loi_climat_resilience_dossier_presse_2021.pdf:28, fr/loi_climat_resilience_dossier_presse_2021.pdf:56 | 1.000 | 0.250 |
| 3 | q0020-fr | En vertu de la loi française Climat et résilience, à quelle condition les vols intérieurs sont-ils limités ? | fr/loi_climat_resilience_dossier_presse_2021.pdf | fr/loi_climat_resilience_dossier_presse_2021.pdf:28, fr/loi_climat_resilience_dossier_presse_2021.pdf:56, fr/loi_climat_resilience_dossier_presse_2021.pdf:22 | 1.000 | 0.333 |
| 4 | q0020-zh | 根据法国《气候与韧性法》，在什么条件下会限制国内航班？ | fr/loi_climat_resilience_dossier_presse_2021.pdf | fr/loi_climat_resilience_dossier_presse_2021.pdf:28, fr/loi_climat_resilience_dossier_presse_2021.pdf:29, fr/loi_climat_resilience_dossier_presse_2021.pdf:22 | 1.000 | 0.333 |
| 5 | q0004-zh | 联合国教科文组织《开放科学建议书》在开放研究数据的获取与管理方面重点强调了哪些原则？ | en/379949eng.pdf, fr/379949fre.pdf, zh/379949chi.pdf | zh/379949chi.pdf:7, zh/379949chi.pdf:9, zh/379949chi.pdf:20 | 1.000 | 0.500 |
| 6 | q0014-zh | 根据IPCC第六次评估报告综合报告决策者摘要，促成有效气候行动的关键条件有哪些？ | en/IPCC_AR6_SYR_SPM.pdf | en/IPCC_AR6_SYR_SPM.pdf:30, en/IPCC_AR6_SYR_SPM.pdf:37, en/IPCC_AR6_SYR_SPM.pdf:38 | 1.000 | 0.500 |
| 7 | q0017-zh | 根据欧盟《人工智能法案》，如果欧盟委员会获悉某通用人工智能模型符合系统性风险条件但提供者未履行通报义务，委员会可以采取什么措施？ | en/OJ_L_202401689_EN_TXT.pdf | en/OJ_L_202401689_EN_TXT.pdf:112, en/OJ_L_202401689_EN_TXT.pdf:29, en/OJ_L_202401689_EN_TXT.pdf:83 | 1.000 | 0.500 |
| 8 | q0006-fr | Selon la Recommandation de l'UNESCO sur l'éthique de l'intelligence artificielle, quelles mesures les États membres sont-ils encouragés à prendre concernant les ensembles de données utilisés pour entraîner et développer les systèmes d'IA ? | en/381137eng.pdf, fr/381137fre.pdf, zh/381137chi.pdf | fr/381137fre.pdf:30, fr/381137fre.pdf:30, fr/381137fre.pdf:36 | 1.000 | 0.500 |
| 9 | q0014-en | According to the IPCC AR6 Synthesis Report Summary for Policymakers, what are the key enablers of effective climate action? | en/IPCC_AR6_SYR_SPM.pdf | en/IPCC_AR6_SYR_SPM.pdf:38, en/IPCC_AR6_SYR_SPM.pdf:37, en/IPCC_AR6_SYR_SPM.pdf:37 | 1.000 | 0.500 |
| 10 | q0007-en | According to UNESCO's Recommendation on the Ethics of Artificial Intelligence, what two legal principles must be respected in the use of data? | en/381137eng.pdf, fr/381137fre.pdf, zh/381137chi.pdf | en/381137eng.pdf:23, en/381137eng.pdf:21, en/381137eng.pdf:14 | 1.000 | 1.000 |
