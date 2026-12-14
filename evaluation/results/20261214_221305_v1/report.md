# Atlas 评估报告

## 运行信息

| 项目 | 值 |
| --- | --- |
| 时间 | 2026-12-14T22:13:05 |
| Git commit | 7c3f84a |
| 模型 (LLM) | deepseek-flash |
| 模型 (Embedding) | qwen3.7-text-embedding-flash |
| 模型 (Reranker) | qwen3-rerank |
| Provider 模式 | cloud |
| 知识库 chunk 数 | 1605 |
| 题数 | 123 |
| 标签 | v1 |
| 数据集 | ..\..\evaluation\datasets\atlas_v1.jsonl |
| 知识库 | atlas-corpus |
| 运行模式 | retrieval, matrix, answers |
| 实验 | A_dense_only, B_lexical_only, C_hybrid_no_translate, D_hybrid_translate, E_full, F_full_candidates_15 |

## 实验对比

| 实验 | N | Recall@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 |
| --- | --- | --- | --- | --- | --- | --- |
| A_dense_only | 99 | 0.5152 [0.4242, 0.6061] | 0.8081 [0.7273, 0.8788] | 0.9394 [0.8889, 0.9798] | 0.6482 [0.5718, 0.7202] | 0.7364 [0.6569, 0.8156] |
| B_lexical_only | 99 | 0.3232 [0.2323, 0.4242] | 0.7677 [0.6869, 0.8485] | 0.8485 [0.7778, 0.9091] | 0.5073 [0.4327, 0.5794] | 0.5893 [0.5159, 0.6568] |
| C_hybrid_no_translate | 99 | 0.3939 [0.2929, 0.4848] | 0.7778 [0.6970, 0.8586] | 0.9091 [0.8485, 0.9596] | 0.5467 [0.4718, 0.6182] | 0.5491 [0.4788, 0.6208] |
| D_hybrid_translate | 99 | 0.6465 [0.5556, 0.7374] | 0.9091 [0.8482, 0.9596] | 0.9697 [0.9394, 1.0000] | 0.7539 [0.6861, 0.8179] | 0.8266 [0.7417, 0.9077] |
| E_full | 99 | 0.8788 [0.8182, 0.9394] | 0.9596 [0.9192, 0.9899] | 0.9697 [0.9394, 1.0000] | 0.9162 [0.8680, 0.9599] | 1.0259 [0.9522, 1.1002] |
| F_full_candidates_15 | 99 | 0.9293 [0.8788, 0.9798] | 0.9697 [0.9394, 1.0000] | 0.9697 [0.9394, 1.0000] | 0.9436 [0.9032, 0.9823] | 1.0188 [0.9467, 1.0921] |

## 同语言 vs 跨语言

| 分组 | 实验 | N | Recall@5 | MRR@10 | nDCG@10 |
| --- | --- | --- | --- | --- | --- |
| 同语言 | A_dense_only | 65 | 0.7692 [0.6615, 0.8769] | 0.6197 [0.5317, 0.7127] | 0.6721 [0.5698, 0.7684] |
| 同语言 | B_lexical_only | 65 | 0.8154 [0.7231, 0.9077] | 0.5629 [0.4650, 0.6581] | 0.6106 [0.5196, 0.6957] |
| 同语言 | C_hybrid_no_translate | 65 | 0.8615 [0.7846, 0.9538] | 0.6858 [0.5932, 0.7799] | 0.6026 [0.5031, 0.7064] |
| 同语言 | D_hybrid_translate | 65 | 0.9231 [0.8615, 0.9846] | 0.7507 [0.6627, 0.8377] | 0.7740 [0.6731, 0.8768] |
| 同语言 | E_full | 65 | 0.9385 [0.8769, 0.9846] | 0.8979 [0.8292, 0.9569] | 0.9697 [0.8850, 1.0538] |
| 同语言 | F_full_candidates_15 | 65 | 0.9538 [0.9077, 1.0000] | 0.9218 [0.8615, 0.9744] | 0.9502 [0.8608, 1.0464] |
| 跨语言 | A_dense_only | 34 | 0.8824 [0.7647, 0.9706] | 0.7028 [0.5845, 0.8163] | 0.8593 [0.7294, 0.9901] |
| 跨语言 | B_lexical_only | 34 | 0.6765 [0.5294, 0.8235] | 0.4010 [0.2840, 0.5173] | 0.5485 [0.4316, 0.6677] |
| 跨语言 | C_hybrid_no_translate | 34 | 0.6176 [0.4412, 0.7647] | 0.2807 [0.2108, 0.3633] | 0.4467 [0.3625, 0.5336] |
| 跨语言 | D_hybrid_translate | 34 | 0.8824 [0.7647, 0.9706] | 0.7599 [0.6496, 0.8709] | 0.9272 [0.7970, 1.0815] |
| 跨语言 | E_full | 34 | 1.0000 [1.0000, 1.0000] | 0.9510 [0.8971, 1.0000] | 1.1335 [1.0242, 1.2638] |
| 跨语言 | F_full_candidates_15 | 34 | 1.0000 [1.0000, 1.0000] | 0.9853 [0.9559, 1.0000] | 1.1499 [1.0401, 1.2765] |

## 矩阵实验 3×3

### A_dense_only

| 问题语言 \ 文档语言 | en | fr | zh |
| --- | --- | --- | --- |
| en | R@5=0.889 / MRR=0.612 (n=18) | R@5=0.667 / MRR=0.504 (n=18) | R@5=0.786 / MRR=0.673 (n=14) |
| fr | R@5=0.778 / MRR=0.607 (n=18) | R@5=0.611 / MRR=0.524 (n=18) | R@5=0.857 / MRR=0.695 (n=14) |
| zh | R@5=0.833 / MRR=0.611 (n=18) | R@5=0.722 / MRR=0.517 (n=18) | R@5=0.857 / MRR=0.620 (n=14) |

### D_hybrid_translate

| 问题语言 \ 文档语言 | en | fr | zh |
| --- | --- | --- | --- |
| en | R@5=0.944 / MRR=0.782 (n=18) | R@5=0.722 / MRR=0.623 (n=18) | R@5=0.786 / MRR=0.608 (n=14) |
| fr | R@5=0.889 / MRR=0.767 (n=18) | R@5=0.889 / MRR=0.656 (n=18) | R@5=0.714 / MRR=0.605 (n=14) |
| zh | R@5=0.944 / MRR=0.773 (n=18) | R@5=0.722 / MRR=0.562 (n=18) | R@5=0.643 / MRR=0.633 (n=14) |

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

- 平均引用准确率: 0.8182 (n=96)

| 问题语言 | N | 平均引用准确率 |
| --- | --- | --- |
| en | 41 | 0.8542 |
| fr | 41 | 0.7939 |
| zh | 41 | 0.8070 |

## 延迟

| 阶段 | p50 (ms) | p95 (ms) |
| --- | --- | --- |
| 检索 embed | 0.0 | 1192.6 |
| 检索 dense | 16.3 | 27.7 |
| 检索 total | 1228.6 | 2053.0 |
| 检索 translate | 0.0 | 1475.9 |
| 检索 lexical | 45.8 | 1444.0 |
| 检索 rerank | 1783.1 | 2025.1 |
| 回答 retrieval | 2024.8 | 3781.0 |
| 回答 generation | 1047.2 | 2925.3 |
| 回答 total | 3332.6 | 4940.9 |
| 检索 A_dense_only total | 1235.8 | 1345.8 |
| 检索 B_lexical_only total | 1214.1 | 2061.4 |
| 检索 C_hybrid_no_translate total | 43.1 | 53.9 |
| 检索 D_hybrid_translate total | 68.4 | 83.2 |
| 检索 E_full total | 2008.0 | 2125.5 |
| 检索 F_full_candidates_15 total | 1643.1 | 1733.7 |

## 成本估算

| 调用类型 | 次数 |
| --- | --- |
| Embedding 调用 | 945 |
| 翻译 LLM 调用 | 596 |
| Rerank 调用 | 348 |
| 回答 LLM 调用 | 112 |

- 近似 token 统计（BGE tokenizer）：query=39438, document=1478779

| 类别 | Token 数 | 单价 (每百万 token) | 估算成本 (CNY) |
| --- | --- | --- | --- |
| Embedding | 32265 | 0.1250 | 0.0040 CNY |
| Rerank | 1256492 | 未知 | 未知（仅 token 数） |
| LLM 输入 | 258221 | 未知 | 未知（仅 token 数） |
| LLM 输出 | 50255 | 未知 | 未知（仅 token 数） |
| 合计（已知部分） | — | — | 0.0040 CNY |

- 缺失单价（仅报告 token 数）: rerank, llm_input, llm_output

## 最差的 10 个 case

按 E_full 下 Recall@10 为 0 以及 MRR@10 最低排序。

| # | case_id | 问题 | 期望文件 | 实际前 3 结果（文件:页码） | Recall@10 | MRR@10 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | q0007-en | According to UNESCO's Recommendation on the Ethics of Artificial Intelligence, what two legal principles must be respected in the use of data? | en/381137eng.pdf, fr/381137fre.pdf, zh/381137chi.pdf | fr/381137fre.pdf:7, fr/381137fre.pdf:41, en/381137eng.pdf:1 | 0.000 | 0.000 |
| 2 | q0007-fr | Selon la Recommandation de l'UNESCO sur l'éthique de l'intelligence artificielle, quels deux principes juridiques doivent être respectés dans l'utilisation des données ? | en/381137eng.pdf, fr/381137fre.pdf, zh/381137chi.pdf | fr/381137fre.pdf:7, fr/381137fre.pdf:1, fr/381137fre.pdf:41 | 0.000 | 0.000 |
| 3 | q0007-zh | 根据联合国教科文组织《人工智能伦理问题建议书》，在使用数据时必须尊重哪两项原则？ | en/381137eng.pdf, fr/381137fre.pdf, zh/381137chi.pdf | zh/381137chi.pdf:7, zh/381137chi.pdf:41, zh/381137chi.pdf:5 | 0.000 | 0.000 |
| 4 | q0006-fr | Selon la Recommandation de l'UNESCO sur l'éthique de l'intelligence artificielle, quelles mesures les États membres sont-ils encouragés à prendre concernant les ensembles de données utilisés pour entraîner et développer les systèmes d'IA ? | en/381137eng.pdf, fr/381137fre.pdf, zh/381137chi.pdf | fr/381137fre.pdf:36, fr/381137fre.pdf:41, fr/381137fre.pdf:7 | 1.000 | 0.167 |
| 5 | q0004-zh | 联合国教科文组织《开放科学建议书》在开放研究数据的获取与管理方面重点强调了哪些原则？ | en/379949eng.pdf, fr/379949fre.pdf, zh/379949chi.pdf | zh/379949chi.pdf:20, zh/379949chi.pdf:29, en/379949eng.pdf:1 | 1.000 | 0.200 |
| 6 | q0020-zh | 根据法国《气候与韧性法》，在什么条件下会限制国内航班？ | fr/loi_climat_resilience_dossier_presse_2021.pdf | fr/loi_climat_resilience_dossier_presse_2021.pdf:28, fr/loi_climat_resilience_dossier_presse_2021.pdf:29, fr/loi_climat_resilience_dossier_presse_2021.pdf:22 | 1.000 | 0.333 |
| 7 | q0004-fr | Quels principes de gouvernance des données la Recommandation de l'UNESCO sur une science ouverte met-elle en avant pour la mise à disposition et la gestion des données de recherche ouvertes ? | en/379949eng.pdf, fr/379949fre.pdf, zh/379949chi.pdf | fr/379949fre.pdf:1, fr/379949fre.pdf:9, fr/379949fre.pdf:29 | 1.000 | 0.500 |
| 8 | q0017-zh | 根据欧盟《人工智能法案》，如果欧盟委员会获悉某通用人工智能模型符合系统性风险条件但提供者未履行通报义务，委员会可以采取什么措施？ | en/OJ_L_202401689_EN_TXT.pdf | en/OJ_L_202401689_EN_TXT.pdf:112, en/OJ_L_202401689_EN_TXT.pdf:29, en/OJ_L_202401689_EN_TXT.pdf:83 | 1.000 | 0.500 |
| 9 | q0020-en | Under France's Loi Climat et résilience, under what condition are domestic flights restricted? | fr/loi_climat_resilience_dossier_presse_2021.pdf | fr/loi_climat_resilience_dossier_presse_2021.pdf:28, fr/loi_climat_resilience_dossier_presse_2021.pdf:22, fr/loi_climat_resilience_dossier_presse_2021.pdf:29 | 1.000 | 0.500 |
| 10 | q0038-zh | 根据《巴黎协定》，《联合国气候变化框架公约》下设立的哪项现有机制被指定为《巴黎协定》的技术机制？ | en/english_paris_agreement.pdf, fr/french_paris_agreement.pdf, zh/chinese_paris_agreement.pdf | zh/chinese_paris_agreement.pdf:1, zh/chinese_paris_agreement.pdf:11, en/english_paris_agreement.pdf:16 | 1.000 | 0.500 |
