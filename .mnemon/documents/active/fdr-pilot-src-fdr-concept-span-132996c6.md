---
id: "132996c6-ba98-4196-9612-8af57e957d93"
title: "概念—片段 FDR 证据 pilot：实现、回归与判据（src/fdr_concept_span）"
description: "记录 src/fdr_concept_span 七文件 pipeline 的接口与口径、已修复的 6 个 bug、合成的 smoke 数字、Day 7 Go/No-Go 与命令；衔接方向 1 研究方案文档 8006d657。"
status: "active"
created_at: "2026-12-06T03:43:34.466Z"
updated_at: "2026-12-06T03:43:34.466Z"
content_hash: "2831fd6f31ecc97b83dcb54ca17f88e9135f01268613bb33eb33eb807351f184"
source_paths:
  - "src/fdr_concept_span/README.md"
  - "src/fdr_concept_span/common.py"
  - "src/fdr_concept_span/build_pilot.py"
  - "src/fdr_concept_span/score_vllm.py"
  - "src/fdr_concept_span/analyze.py"
  - "tools/validate_build.py"
  - "tools/fake_scores.py"
  - "tools/inspect_donors.py"
  - "docs/研究方向建议-v2.md"
session_ids:
  - "mnemon-review-v1-f2bde0ff-3626-4974-b031-801b4315a729"
memory_body_ids:
  []
---

# 概念—片段 FDR 证据 pilot：实现与回归

方向 1（概念—片段的 FDR 受控证据）的落地实现。研究动机、排序与论文层面判据见既有文档 `8006d657-75ce-48c6-a1a8-5aa998a629b3`；本文只记录**已完成代码的真实接口、口径、回归结果与运行方式**。截至本记录：无 GPU 部分已在本机跑通；真实 GLM-4-9B 打分仍需 32G 机器。

## 文件与职责

| 文件 | 职责 |
|---|---|
| `src/fdr_concept_span/README.md` | 运行命令、指标口径、Go/No-Go、排错；是操作入口 |
| `src/fdr_concept_span/common.py` | 路径、prompt/verbalizer、数据加载、span 与数值工具 |
| `src/fdr_concept_span/build_pilot.py` | 候选、对照片段、donor 池、每候选 4 个 variant |
| `src/fdr_concept_span/score_vllm.py` | vLLM 批量打分，`--resume` 断点续跑，`--dry_run` 只数 prompt |
| `src/fdr_concept_span/analyze.py` | mirror/signed 统计量、FDR 选择、基线、删除效应、诊断、bootstrap CI |
| `tools/validate_build.py` | 校验 span/control/donor/variant 不变量（输出 `VALIDATION_OK`） |
| `tools/fake_scores.py` | 无 GPU 时生成合成分数，打通 analyze 代码路径 |
| `tools/inspect_donors.py` | 人工查看 donor 是否自然 |

## 数据事实与本机回归

- 输入：`132` 个概念、`2411` 条 concept records、`2411` 条 toxicn、`1605` 条 STATE state_contents、`508` 个 lexicon words；donor 池 `100` keys。`dups=0`。
- 3 文档回归：120 对、480 variant、gold 召回 1.000（9/9）、`views_per_candidate=4.00`、`VALIDATION_OK`。
- 20 文档 smoke：690 对、2,760 variant、gold 召回 0.959、`skipped_missing_variants=0`；自然场景（`--include_gold 0`）也能跑通。
- 打分 dry-run：2,760 个 prompt、batch 128 约 22 批；500 文档 pilot 约 7–8 万 prompt，32G vLLM + prefix caching 下小时级（留 1–2 天）。

### 合成分数结果（**不是科学结论**，仅验证代码路径）

| 配置 | 选中 | FDR | power | AUROC | top-k 基线 FDR |
|---|---|---|---|---|---|
| 20 文档 mirror, q=0.1 | 283/690 | 0.046 | 0.947 | 1.0 | 0.498 |
| 20 文档 signed, q=0.1 | 283/690 | 0.046 | 0.947 | 1.0 | 0.509 |
| 3 文档 mirror, q=0.1 | 43/120 | 0.070 | 0.889 | 1.0 | 0.558 |

calibration 在 q=0.05/0.10/0.20 上单调（20 文档 mirror：FDR 0.027/0.046/0.159，选中 185/283/339）；`null_mean≈0`、`null_sd≈0.02`；删除效应 `cohen_d_vs_random≈2.4`（合成数据偏乐观）。

## 已修复的 6 个 bug（重跑时别再引入）

1. **AUROC 标签错位**：原来把排序后的 rank 与原始标签 zip，合成数据上 AUC 显示 0.32；修正后 1.0。
2. **FDR 阈值方向反了**：曾取“最大可行 t”，导致 q 越大选得越少。现按 Gaussian-mirror/knockoff 惯例取**最小可行 t**（最包容且 FDP ≤ q），q 单调。
3. **STATE 记录内 Target/Argument 未合并**：现于 `extract_state_gold` 内 merge，避免重叠 gold 重复计数。
4. **gold 候选判定过松**：原“有重叠即 true”，长从句会轻易命中；现要求 **IoU ≥ 0.5 或完全包含于 gold 且长度 ≥ 2**。
5. **donor 池只覆盖 2–8 字**：长片段退化为随机字符；现建 **1–20 字**，短文本无对照片段时跳过并报告。
6. **mirror 零对称性风险**：合成数据里“非 gold 候选比对照掉得少”会让 mirror 把一致负 D 当正 M（q=0.05 时 FDR 曾到 0.25）。现保留 CORAL 式 mirror 为默认，另加 `--statistic signed`（`(D1+D2)/2`，单侧）作对照；`null_mean` 偏离 0 时告警。

## analyze.py 口径要点

- 统计量可选 `mirror`（默认）/ `signed`，`select_fdr(rows, q, min_pairs, stat_key)` 按文档分别选，再并集。
- 指标：`fdr`、`power_span`、`set_size`、`auroc_pair`、`mean_threshold`、bootstrap CI；基线 `topn_score_source`、`random_same_size`、`oracle_gold`、`all_pairs` 均取与 method 相同的每文档集合大小。
- 诊断：`null_mean/null_sd/null_skew/frac_null_positive/gold_mean/gold_sd/candidate_recall/concept_dups`；`null_mean > 0.2*null_sd` 打印告警。
- 输出：`summary.json`、`table.csv`（UTF-8-BOM）、`selections.json`。

## Day 7 Go / No-Go

- `|null_mean| < 0.2 * null_sd` 且 `null_skew` 接近 0；`candidate_recall ≥ 0.5`。
- q=0.1：pilot `fdr ≤ 0.15` 且 `power_span ≥ 0.4`（正式 ≥0.6）；`topn_score_source.fdr` 应明显更高；`deletion.cohen_d_vs_random ≥ 0.3`。
- null 偏了就换 `--statistic signed`；两者都偏说明 donor/对照零对称性不成立，按计划转方向 2，**不要靠加数据硬救**。

## 先跑什么

```powershell
cd D:\dshg
python src\fdr_concept_span\build_pilot.py --n_docs 5 --gold_candidates 4 --out_dir experiments\fdr_concept_span\smoke
python tools\validate_build.py --out_dir experiments\fdr_concept_span\smoke
python src\fdr_concept_span\score_vllm.py --views experiments\fdr_concept_span\smoke\views.jsonl --out experiments\fdr_concept_span\smoke\scores.jsonl --model_path D:\fscbm\models\glm-4-9b-chat --dry_run
```

正式 pilot：500 文档（`build → score → analyze`，`--q 0.1 --bootstrap 500`）；全量 2,411 条用 `--n_docs 2411 --include_gold 0`，此时 power 不可直接测，以 `candidate_recall` 报告覆盖率、power 以受控 pilot 为准。跨域需换 `--toxicn_test/--toxicn_train/--concept_json` 与 COLD 词典。
