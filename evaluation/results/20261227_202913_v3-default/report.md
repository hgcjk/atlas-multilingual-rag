# Atlas 评估报告

## 运行信息

| 项目 | 值 |
| --- | --- |
| 时间 | 2026-12-27T20:29:13 |
| Git commit | dee10f2 |
| 模型 (LLM) | deepseek-flash |
| 模型 (Embedding) | qwen3.7-text-embedding-flash |
| 模型 (Reranker) | qwen3-rerank |
| Provider 模式 | cloud |
| 知识库 chunk 数 | 1605 |
| 题数 | 123 |
| 标签 | v3-default |
| 数据集 | ..\..\evaluation\datasets\atlas_v1.jsonl |
| 知识库 | atlas-corpus-ctx |
| 运行模式 | retrieval, matrix, answers |
| 实验 | A_dense_only, B_lexical_only, C_hybrid_no_translate, D_hybrid_translate, E_full, F_full_candidates_15 |

## 实验对比

Hit@k：前 k 条里至少有一条相关；Evidence Recall@5：标准证据被前 5 条覆盖的比例。方括号为 95% 区间，按题（item）整组重采样，因为同一题的多个语言版本不独立。

| 实验 | N | Hit@1 | Hit@5 | Hit@10 | Evidence Recall@5 | MRR@10 | nDCG@10 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A_dense_only | 99 | 0.6667 [0.5253, 0.8081] | 0.8990 [0.7980, 0.9798] | 0.9394 [0.8586, 0.9899] | 0.7475 [0.6464, 0.8468] | 0.7696 [0.6535, 0.8737] | 0.7439 [0.6454, 0.8338] |
| B_lexical_only | 99 | 0.4040 [0.2725, 0.5354] | 0.8384 [0.7071, 0.9394] | 0.9192 [0.8182, 0.9899] | 0.7559 [0.6364, 0.8586] | 0.5930 [0.4797, 0.6931] | 0.6390 [0.5455, 0.7214] |
| C_hybrid_no_translate | 99 | 0.5859 [0.4545, 0.6970] | 0.8889 [0.7977, 0.9596] | 0.9394 [0.8586, 1.0000] | 0.5909 [0.4949, 0.6970] | 0.7131 [0.6098, 0.7984] | 0.5889 [0.5161, 0.6623] |
| D_hybrid_translate | 99 | 0.7778 [0.6465, 0.8889] | 0.9596 [0.8889, 1.0000] | 0.9697 [0.9091, 1.0000] | 0.8535 [0.7710, 0.9327] | 0.8539 [0.7576, 0.9325] | 0.8321 [0.7437, 0.9012] |
| E_full | 99 | 0.9091 [0.8182, 0.9798] | 0.9899 [0.9697, 1.0000] | 0.9899 [0.9697, 1.0000] | 0.8990 [0.8283, 0.9630] | 0.9436 [0.8854, 0.9848] | 0.8902 [0.8271, 0.9471] |
| F_full_candidates_15 | 99 | 0.9293 [0.8485, 0.9899] | 0.9899 [0.9697, 1.0000] | 0.9899 [0.9697, 1.0000] | 0.8990 [0.8249, 0.9630] | 0.9562 [0.9074, 0.9899] | 0.9030 [0.8450, 0.9536] |

## 同语言 vs 跨语言

| 分组 | 实验 | N | Hit@5 | MRR@10 | nDCG@10 |
| --- | --- | --- | --- | --- | --- |
| 同语言 | A_dense_only | 65 | 0.9077 [0.7887, 1.0000] | 0.7556 [0.6173, 0.8708] | 0.7093 [0.5813, 0.8184] |
| 同语言 | B_lexical_only | 65 | 0.8923 [0.7647, 0.9849] | 0.6892 [0.5563, 0.7959] | 0.7050 [0.5870, 0.8037] |
| 同语言 | C_hybrid_no_translate | 65 | 0.9385 [0.8333, 1.0000] | 0.8390 [0.7256, 0.9276] | 0.6043 [0.5224, 0.6970] |
| 同语言 | D_hybrid_translate | 65 | 0.9538 [0.8548, 1.0000] | 0.8659 [0.7547, 0.9524] | 0.8191 [0.7099, 0.9065] |
| 同语言 | E_full | 65 | 0.9846 [0.9516, 1.0000] | 0.9513 [0.9023, 0.9887] | 0.8674 [0.7904, 0.9359] |
| 同语言 | F_full_candidates_15 | 65 | 0.9846 [0.9516, 1.0000] | 0.9590 [0.9127, 0.9925] | 0.8787 [0.8017, 0.9454] |
| 跨语言 | A_dense_only | 34 | 0.8824 [0.6970, 1.0000] | 0.7964 [0.6308, 0.9344] | 0.8100 [0.6636, 0.9222] |
| 跨语言 | B_lexical_only | 34 | 0.7353 [0.5429, 0.9143] | 0.4090 [0.3016, 0.5339] | 0.5127 [0.4110, 0.6158] |
| 跨语言 | C_hybrid_no_translate | 34 | 0.7941 [0.6061, 0.9375] | 0.4725 [0.3481, 0.6078] | 0.5594 [0.4310, 0.6816] |
| 跨语言 | D_hybrid_translate | 34 | 0.9706 [0.9091, 1.0000] | 0.8309 [0.7000, 0.9480] | 0.8569 [0.7621, 0.9396] |
| 跨语言 | E_full | 34 | 1.0000 [1.0000, 1.0000] | 0.9289 [0.8311, 1.0000] | 0.9339 [0.8569, 0.9900] |
| 跨语言 | F_full_candidates_15 | 34 | 1.0000 [1.0000, 1.0000] | 0.9510 [0.8710, 1.0000] | 0.9493 [0.8893, 0.9903] |

## 矩阵实验 3×3

### A_dense_only

| 问题语言 \ 文档语言 | en | fr | zh |
| --- | --- | --- | --- |
| en | Hit@5=0.889 / MRR=0.783 (n=18) | Hit@5=0.778 / MRR=0.544 (n=18) | Hit@5=0.857 / MRR=0.760 (n=14) |
| fr | Hit@5=0.889 / MRR=0.767 (n=18) | Hit@5=0.833 / MRR=0.630 (n=18) | Hit@5=0.929 / MRR=0.810 (n=14) |
| zh | Hit@5=0.889 / MRR=0.671 (n=18) | Hit@5=0.778 / MRR=0.585 (n=18) | Hit@5=0.929 / MRR=0.824 (n=14) |

### D_hybrid_translate

| 问题语言 \ 文档语言 | en | fr | zh |
| --- | --- | --- | --- |
| en | Hit@5=0.944 / MRR=0.878 (n=18) | Hit@5=0.889 / MRR=0.664 (n=18) | Hit@5=0.929 / MRR=0.779 (n=14) |
| fr | Hit@5=0.944 / MRR=0.831 (n=18) | Hit@5=0.889 / MRR=0.764 (n=18) | Hit@5=0.929 / MRR=0.893 (n=14) |
| zh | Hit@5=0.944 / MRR=0.852 (n=18) | Hit@5=0.889 / MRR=0.698 (n=18) | Hit@5=0.929 / MRR=0.821 (n=14) |

### F_full_candidates_15

| 问题语言 \ 文档语言 | en | fr | zh |
| --- | --- | --- | --- |
| en | Hit@5=1.000 / MRR=1.000 (n=18) | Hit@5=0.944 / MRR=0.944 (n=18) | Hit@5=0.929 / MRR=0.929 (n=14) |
| fr | Hit@5=1.000 / MRR=0.972 (n=18) | Hit@5=0.944 / MRR=0.917 (n=18) | Hit@5=0.929 / MRR=0.893 (n=14) |
| zh | Hit@5=0.944 / MRR=0.917 (n=18) | Hit@5=1.000 / MRR=0.880 (n=18) | Hit@5=1.000 / MRR=1.000 (n=14) |

## 拒答评估

| 类型 | 数量 |
| --- | --- |
| 作答，未检查对错 (correct_answer) | 99 |
| 正确拒答 (correct_refusal) | 24 |
| 误拒 (false_refusal) | 0 |
| 误答 (false_answer) | 0 |

| 指标 | 比例 |
| --- | --- |
| 拒答准确率 (refusal_accuracy) | 100.0% |
| 误拒率 (false_refusal_rate) | 0.0% |
| 误答率 (false_answer_rate) | 0.0% |

## 引用准确率

- 平均引用准确率: 0.8141 (n=99)
- 带引用的回答: 99 / 99（没有引用的回答不计入上面的准确率）

| 问题语言 | N | 平均引用准确率 |
| --- | --- | --- |
| en | 41 | 0.8076 |
| fr | 41 | 0.8268 |
| zh | 41 | 0.8081 |

## 延迟

| 阶段 | p50 (ms) | p95 (ms) |
| --- | --- | --- |
| 检索 embed | 1265.8 | 1770.6 |
| 检索 dense | 16.2 | 27.9 |
| 检索 total | 1451.6 | 4110.8 |
| 检索 translate | 1278.1 | 2313.8 |
| 检索 lexical | 1345.7 | 2410.4 |
| 检索 rerank | 1991.0 | 2372.0 |
| 回答 retrieval | 2763.1 | 3936.2 |
| 回答 generation | 1166.9 | 4188.7 |
| 回答 total | 4097.6 | 7439.0 |
| 检索 A_dense_only total | 1300.8 | 2025.6 |
| 检索 B_lexical_only total | 1292.5 | 2709.4 |
| 检索 C_hybrid_no_translate total | 1302.4 | 1815.4 |
| 检索 D_hybrid_translate total | 1424.5 | 2765.7 |
| 检索 E_full total | 3638.6 | 4943.4 |
| 检索 F_full_candidates_15 total | 3146.3 | 4463.5 |

- 各实验开始前清空了进程内的查询向量 / 翻译缓存；同一实验内重复的问题会命中缓存。

## 成本估算

| 调用类型 | 次数 |
| --- | --- |
| Embedding 调用 | 1068 |
| 翻译 LLM 调用 | 719 |
| Rerank 调用 | 471 |
| 回答 LLM 调用 | 117 |

- 近似 token 统计（BGE tokenizer）：query=43924, document=3324415

| 类别 | Token 数 | 单价 (每百万 token) | 估算成本 (CNY) |
| --- | --- | --- | --- |
| Embedding | 36497 | 0.1250 | 0.0046 CNY |
| Rerank | 3362464 | 0.5000 | 1.6812 CNY |
| LLM 输入 | 282147 | 未知 | 未知（仅 token 数） |
| LLM 输出 | 61060 | 未知 | 未知（仅 token 数） |
| 合计（已知部分） | — | — | 1.6858 CNY |

- 缺失单价（仅报告 token 数）: llm_input, llm_output

## 最差的 10 个 case

按 E_full 下 Hit@10 为 0 以及 MRR@10 最低排序。

| # | case_id | 问题 | 期望文件 | 实际前 3 结果（文件:页码） | Hit@10 | MRR@10 |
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
