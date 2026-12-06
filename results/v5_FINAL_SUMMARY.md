# GeoTKG v5 最终实验结果汇总（2026-10-09）

## 最终配置（config.py）
- RRF_SEMANTIC_RAW=True；RRF_RAW_WEIGHTS={"coarse":0.1,"gsd_semantic":0.9}（语义原始分融合）
- USE_INTENT_BOOST=False（原始分融合下 intent boost 有害）
- LLM_TOP1_ARBITRATION=True（top-1 排名锚定 + 分歧二元仲裁）
- 代表运行：v5b；3 次生产管线重复（v5/v5b/v5c），跨运行 SD≤0.0031

## 主表（800 任务，Recall@1 / Recall@5）
### 显式
| 方法 | R@1 | R@5 | MRR |
|---|---|---|---|
| B7 Dense+LLM（最强基线） | 0.6717 | 0.9081 | 0.8389 |
| B6 ReAct | 0.6204 | 0.8335 | 0.7775 |
| B8 BM25+LLM | 0.6454 | 0.8477 | 0.8009 |
| B3 Dense（无LLM最强） | 0.5787 | 0.8287 | 0.7593 |
| **B5 GeoTKG索引（无LLM）** | **0.6431** | **0.8762** | **0.8146** |
| **B10 GeoTKG+LLM** | **0.6742** | **0.9150** | **0.8422** |

### 隐式
| 方法 | R@1 | R@5 | MRR |
|---|---|---|---|
| B7 Dense+LLM | 0.6617 | 0.8629 | 0.8113 |
| B6 ReAct | 0.6327 | 0.8712 | 0.7997 |
| B3 Dense | 0.4304 | 0.6104 | 0.5614 |
| **B5 GeoTKG索引（无LLM）** | **0.4571** | **0.6750** | **0.6202** |
| **B10 GeoTKG+LLM** | **0.6669** | **0.9100** | **0.8349** |

## B10 分层 vs B7（3 次重复均值±SD，hit@1 McNemar win/lose/p）
### 显式
- core(305): 0.8175±.003 vs 0.8164（n.s. 14-15/14-13）；R@5 0.9246 vs 0.9180
- longtail(320): 0.6448±.002 vs 0.6531（n.s. 20/23）；R@5 0.8958 vs 0.9094
- multi(175): **0.4762 vs 0.4533（p=0.008，8/0，三次一致）**；R@5 0.9248 vs 0.8886
- ALL: **0.6737±.001 vs 0.6717（n.s.）**；R@5 0.9131 vs 0.9081
### 隐式
- core: 0.8579 vs 0.8689（n.s.）；longtail: 0.6063 vs 0.6219（n.s.）
- multi: **0.4451 vs 0.3733（p<0.0001，30/5）**；R@5 0.9194 vs 0.7505（+16.9pp，12/0）
- ALL: 0.6669±.001 vs 0.6617（p≈0.1）；**R@5 0.9111 vs 0.8629（p=0.008~0.015，43/21）**

## 全基线配对（hit@1，B10 独赢/独负/p）
- 显式 ALL：vs B1 84/30***、vs B6 80/34***、vs B8 64/36 (p=.007)、vs B9 100/26***、vs B7 42/36 n.s.
- 隐式 ALL：vs B1 144/32***、vs B6 81/55 (p=.032)、vs B8 126/49***、vs B9 79/42 (p=.001)、vs B7 61/44 n.s.
- B5 vs B3（无LLM对比）：显式 99/45***、隐式 91/56 (p=.005)
- 旧 GeoTKG(v3/v4)→v5：显式 R@1 0.6354→0.6742（46/18 p=.0006）

## 延迟（s/任务，实测）：B5=0.31；B10=1.46显式/1.53隐式；B7=1.60/1.41；B6=4.25/4.48

## 产物
- per-task：results/main_experiment_per_task__{explicit,implicit}_800_v5_final.json（11基线）
- 聚合：results/main_experiment_results__{explicit,implicit}_800_v5_final.json
- 统计：results/v5_final_stats.json；重复：results/v5_replicates_summary.json
- 三次原始：*_v5_arbitration / _v5b / _v5c；实验变体：b10_prompt_variants__{explicit,implicit}.json
