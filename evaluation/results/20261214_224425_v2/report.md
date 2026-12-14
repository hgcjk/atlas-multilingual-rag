# Atlas 评估报告

## 运行信息

| 项目 | 值 |
| --- | --- |
| 时间 | 2026-12-14T22:44:25 |
| Git commit | 19ce353 |
| 模型 (LLM) | deepseek-flash |
| 模型 (Embedding) | qwen3.7-text-embedding-flash |
| 模型 (Reranker) | qwen3-rerank |
| Provider 模式 | cloud |
| 知识库 chunk 数 | 1605 |
| 题数 | 123 |
| 标签 | v2 |
| 数据集 | ..\..\evaluation\datasets\atlas_v1.jsonl |
| 知识库 | atlas-corpus |
| 运行模式 | retrieval, matrix, answers |
| 实验 | A_dense_only, B_lexical_only, C_hybrid_no_translate, D_hybrid_translate, E_full, F_full_candidates_15 |

## 实验对比

| 实验 | N | Recall@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 |
| --- | --- | --- | --- | --- | --- | --- |
| A_dense_only | 99 | 0.5051 [0.4040, 0.5960] | 0.8081 [0.7273, 0.8788] | 0.9394 [0.8889, 0.9798] | 0.6424 [0.5659, 0.7144] | 0.6544 [0.5892, 0.7158] |
| B_lexical_only | 99 | 0.3232 [0.2323, 0.4242] | 0.7374 [0.6465, 0.8182] | 0.8586 [0.7879, 0.9192] | 0.5106 [0.4372, 0.5848] | 0.5380 [0.4723, 0.6009] |
| C_hybrid_no_translate | 99 | 0.3939 [0.2929, 0.4848] | 0.7879 [0.7071, 0.8588] | 0.9091 [0.8485, 0.9596] | 0.5462 [0.4717, 0.6170] | 0.5010 [0.4460, 0.5533] |
| D_hybrid_translate | 99 | 0.6465 [0.5556, 0.7374] | 0.9091 [0.8485, 0.9596] | 0.9596 [0.9192, 0.9899] | 0.7467 [0.6786, 0.8113] | 0.7171 [0.6582, 0.7699] |
| E_full | 99 | 0.8788 [0.8182, 0.9394] | 0.9495 [0.9091, 0.9899] | 0.9596 [0.9192, 0.9899] | 0.9128 [0.8623, 0.9583] | 0.8746 [0.8262, 0.9168] |
| F_full_candidates_15 | 99 | 0.9293 [0.8788, 0.9798] | 0.9697 [0.9394, 1.0000] | 0.9697 [0.9394, 1.0000] | 0.9436 [0.9032, 0.9823] | 0.8924 [0.8460, 0.9334] |

## 同语言 vs 跨语言

| 分组 | 实验 | N | Recall@5 | MRR@10 | nDCG@10 |
| --- | --- | --- | --- | --- | --- |
| 同语言 | A_dense_only | 65 | 0.7692 [0.6615, 0.8769] | 0.6197 [0.5317, 0.7127] | 0.6101 [0.5316, 0.6915] |
| 同语言 | B_lexical_only | 65 | 0.7846 [0.6769, 0.8769] | 0.5610 [0.4644, 0.6531] | 0.5637 [0.4852, 0.6386] |
| 同语言 | C_hybrid_no_translate | 65 | 0.8769 [0.8000, 0.9538] | 0.6863 [0.5932, 0.7799] | 0.5462 [0.4736, 0.6172] |
| 同语言 | D_hybrid_translate | 65 | 0.9385 [0.8769, 0.9846] | 0.7568 [0.6656, 0.8487] | 0.6973 [0.6219, 0.7694] |
| 同语言 | E_full | 65 | 0.9385 [0.8769, 0.9846] | 0.8979 [0.8292, 0.9569] | 0.8416 [0.7782, 0.8998] |
| 同语言 | F_full_candidates_15 | 65 | 0.9538 [0.9077, 1.0000] | 0.9218 [0.8615, 0.9744] | 0.8438 [0.7777, 0.9018] |
| 跨语言 | A_dense_only | 34 | 0.8824 [0.7647, 0.9706] | 0.6860 [0.5703, 0.8050] | 0.7389 [0.6369, 0.8354] |
| 跨语言 | B_lexical_only | 34 | 0.6471 [0.5000, 0.7941] | 0.4144 [0.3009, 0.5343] | 0.4888 [0.3858, 0.5961] |
| 跨语言 | C_hybrid_no_translate | 34 | 0.6176 [0.4412, 0.7647] | 0.2782 [0.2084, 0.3623] | 0.4146 [0.3404, 0.4935] |
| 跨语言 | D_hybrid_translate | 34 | 0.8529 [0.7353, 0.9706] | 0.7272 [0.6031, 0.8498] | 0.7550 [0.6665, 0.8462] |
| 跨语言 | E_full | 34 | 0.9706 [0.9118, 1.0000] | 0.9412 [0.8676, 1.0000] | 0.9377 [0.8667, 0.9876] |
| 跨语言 | F_full_candidates_15 | 34 | 1.0000 [1.0000, 1.0000] | 0.9853 [0.9559, 1.0000] | 0.9852 [0.9612, 1.0000] |

## 矩阵实验 3×3

### A_dense_only

| 问题语言 \ 文档语言 | en | fr | zh |
| --- | --- | --- | --- |
| en | R@5=0.889 / MRR=0.621 (n=18) | R@5=0.667 / MRR=0.507 (n=18) | R@5=0.786 / MRR=0.685 (n=14) |
| fr | R@5=0.778 / MRR=0.600 (n=18) | R@5=0.611 / MRR=0.527 (n=18) | R@5=0.929 / MRR=0.663 (n=14) |
| zh | R@5=0.833 / MRR=0.611 (n=18) | R@5=0.722 / MRR=0.517 (n=18) | R@5=0.857 / MRR=0.621 (n=14) |

### D_hybrid_translate

| 问题语言 \ 文档语言 | en | fr | zh |
| --- | --- | --- | --- |
| en | R@5=0.944 / MRR=0.782 (n=18) | R@5=0.722 / MRR=0.634 (n=18) | R@5=0.857 / MRR=0.729 (n=14) |
| fr | R@5=0.889 / MRR=0.730 (n=18) | R@5=0.889 / MRR=0.656 (n=18) | R@5=0.786 / MRR=0.667 (n=14) |
| zh | R@5=0.944 / MRR=0.780 (n=18) | R@5=0.778 / MRR=0.580 (n=18) | R@5=0.643 / MRR=0.597 (n=14) |

### E_full

| 问题语言 \ 文档语言 | en | fr | zh |
| --- | --- | --- | --- |
| en | R@5=1.000 / MRR=0.903 (n=18) | R@5=0.889 / MRR=0.815 (n=18) | R@5=0.857 / MRR=0.865 (n=14) |
| fr | R@5=1.000 / MRR=0.935 (n=18) | R@5=0.944 / MRR=0.907 (n=18) | R@5=1.000 / MRR=0.881 (n=14) |
| zh | R@5=1.000 / MRR=0.798 (n=18) | R@5=0.889 / MRR=0.804 (n=18) | R@5=1.000 / MRR=0.946 (n=14) |

## 拒答评估

| 类型 | 数量 |
| --- | --- |
| 正确回答 (correct_answer) | 97 |
| 正确拒答 (correct_refusal) | 24 |
| 误拒 (false_refusal) | 2 |
| 误答 (false_answer) | 0 |

| 指标 | 比例 |
| --- | --- |
| 拒答准确率 (refusal_accuracy) | 98.4% |
| 误拒率 (false_refusal_rate) | 2.0% |
| 误答率 (false_answer_rate) | 0.0% |

## 引用准确率

- 平均引用准确率: 0.8373 (n=97)

| 问题语言 | N | 平均引用准确率 |
| --- | --- | --- |
| en | 41 | 0.8766 |
| fr | 41 | 0.7854 |
| zh | 41 | 0.8516 |

## 延迟

| 阶段 | p50 (ms) | p95 (ms) |
| --- | --- | --- |
| 检索 embed | 1166.5 | 1228.2 |
| 检索 dense | 16.2 | 27.5 |
| 检索 total | 1281.8 | 3532.9 |
| 检索 translate | 1151.6 | 2231.8 |
| 检索 lexical | 1231.4 | 2132.0 |
| 检索 rerank | 1837.1 | 2013.7 |
| 回答 retrieval | 3218.8 | 4005.7 |
| 回答 generation | 1019.3 | 3325.6 |
| 回答 total | 4329.4 | 6783.4 |
| 检索 A_dense_only total | 1197.6 | 1256.3 |
| 检索 B_lexical_only total | 1242.5 | 2349.8 |
| 检索 C_hybrid_no_translate total | 1202.9 | 1250.6 |
| 检索 D_hybrid_translate total | 1285.4 | 2440.5 |
| 检索 E_full total | 3242.7 | 3868.4 |
| 检索 F_full_candidates_15 total | 2868.2 | 3811.6 |

- 各实验开始前清空了进程内的查询向量 / 翻译缓存；同一实验内重复的问题会命中缓存。

## 成本估算

| 调用类型 | 次数 |
| --- | --- |
| Embedding 调用 | 945 |
| 翻译 LLM 调用 | 596 |
| Rerank 调用 | 348 |
| 回答 LLM 调用 | 123 |

- 近似 token 统计（BGE tokenizer）：query=39839, document=1505948

| 类别 | Token 数 | 单价 (每百万 token) | 估算成本 (CNY) |
| --- | --- | --- | --- |
| Embedding | 32265 | 0.1250 | 0.0040 CNY |
| Rerank | 1255992 | 未知 | 未知（仅 token 数） |
| LLM 输入 | 286291 | 未知 | 未知（仅 token 数） |
| LLM 输出 | 51649 | 未知 | 未知（仅 token 数） |
| 合计（已知部分） | — | — | 0.0040 CNY |

- 缺失单价（仅报告 token 数）: rerank, llm_input, llm_output

## 最差的 10 个 case

按 E_full 下 Recall@10 为 0 以及 MRR@10 最低排序。

| # | case_id | 问题 | 期望文件 | 实际前 3 结果（文件:页码） | Recall@10 | MRR@10 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | q0007-en | According to UNESCO's Recommendation on the Ethics of Artificial Intelligence, what two legal principles must be respected in the use of data? | en/381137eng.pdf, fr/381137fre.pdf, zh/381137chi.pdf | fr/381137fre.pdf:7, fr/381137fre.pdf:41, en/381137eng.pdf:1 | 0.000 | 0.000 |
| 2 | q0007-fr | Selon la Recommandation de l'UNESCO sur l'éthique de l'intelligence artificielle, quels deux principes juridiques doivent être respectés dans l'utilisation des données ? | en/381137eng.pdf, fr/381137fre.pdf, zh/381137chi.pdf | fr/381137fre.pdf:7, fr/381137fre.pdf:1, fr/381137fre.pdf:41 | 0.000 | 0.000 |
| 3 | q0007-zh | 根据联合国教科文组织《人工智能伦理问题建议书》，在使用数据时必须尊重哪两项原则？ | en/381137eng.pdf, fr/381137fre.pdf, zh/381137chi.pdf | zh/381137chi.pdf:7, zh/381137chi.pdf:41, zh/381137chi.pdf:5 | 0.000 | 0.000 |
| 4 | q0020-zh | 根据法国《气候与韧性法》，在什么条件下会限制国内航班？ | fr/loi_climat_resilience_dossier_presse_2021.pdf | fr/loi_climat_resilience_dossier_presse_2021.pdf:29, en/OJ_L_202401689_EN_TXT.pdf:48, fr/loi_climat_resilience_dossier_presse_2021.pdf:29 | 0.000 | 0.000 |
| 5 | q0006-fr | Selon la Recommandation de l'UNESCO sur l'éthique de l'intelligence artificielle, quelles mesures les États membres sont-ils encouragés à prendre concernant les ensembles de données utilisés pour entraîner et développer les systèmes d'IA ? | en/381137eng.pdf, fr/381137fre.pdf, zh/381137chi.pdf | fr/381137fre.pdf:36, fr/381137fre.pdf:41, fr/381137fre.pdf:7 | 1.000 | 0.167 |
| 6 | q0004-zh | 联合国教科文组织《开放科学建议书》在开放研究数据的获取与管理方面重点强调了哪些原则？ | en/379949eng.pdf, fr/379949fre.pdf, zh/379949chi.pdf | zh/379949chi.pdf:20, zh/379949chi.pdf:29, en/379949eng.pdf:1 | 1.000 | 0.200 |
| 7 | q0004-fr | Quels principes de gouvernance des données la Recommandation de l'UNESCO sur une science ouverte met-elle en avant pour la mise à disposition et la gestion des données de recherche ouvertes ? | en/379949eng.pdf, fr/379949fre.pdf, zh/379949chi.pdf | fr/379949fre.pdf:1, fr/379949fre.pdf:9, fr/379949fre.pdf:29 | 1.000 | 0.500 |
| 8 | q0017-zh | 根据欧盟《人工智能法案》，如果欧盟委员会获悉某通用人工智能模型符合系统性风险条件但提供者未履行通报义务，委员会可以采取什么措施？ | en/OJ_L_202401689_EN_TXT.pdf | en/OJ_L_202401689_EN_TXT.pdf:112, en/OJ_L_202401689_EN_TXT.pdf:29, en/OJ_L_202401689_EN_TXT.pdf:83 | 1.000 | 0.500 |
| 9 | q0020-en | Under France's Loi Climat et résilience, under what condition are domestic flights restricted? | fr/loi_climat_resilience_dossier_presse_2021.pdf | fr/loi_climat_resilience_dossier_presse_2021.pdf:28, fr/loi_climat_resilience_dossier_presse_2021.pdf:22, fr/loi_climat_resilience_dossier_presse_2021.pdf:29 | 1.000 | 0.500 |
| 10 | q0038-zh | 根据《巴黎协定》，《联合国气候变化框架公约》下设立的哪项现有机制被指定为《巴黎协定》的技术机制？ | en/english_paris_agreement.pdf, fr/french_paris_agreement.pdf, zh/chinese_paris_agreement.pdf | zh/chinese_paris_agreement.pdf:1, zh/chinese_paris_agreement.pdf:11, en/english_paris_agreement.pdf:16 | 1.000 | 0.500 |
