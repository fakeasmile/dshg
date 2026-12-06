---
id: "c6c01707-e319-473f-96ee-1f6e3961b5ec"
title: "方向1 打分交接（修订）：扁平 scripts、data/concepts 与 5 个前置文件"
description: "记录用户明确目录约定后的最终交接状态：删除 bundle/staging/smoke，scripts 扁平 8 个脚本，concepts.csv 迁到 data/concepts；AutoDL 只需上传 5 个文件，执行纯 python 命令；含本地 analyze 命令与接口注意。为 087e8fa0 的布局/打包部分之修订，build 与证据细节仍见该文档。"
status: "active"
created_at: "2026-12-06T04:50:09.539Z"
updated_at: "2026-12-06T04:50:09.539Z"
content_hash: "36257b841b6e49133d2d88c5fc6cd09adc14f6902df157c5c34cab05c1f253d1"
source_paths:
  - "scripts/score_vllm.py"
  - "scripts/common.py"
  - "scripts/check_llm_env.py"
  - "scripts/analyze.py"
  - "scripts/build_pilot.py"
  - "data/concepts/concepts.csv"
  - "results/pilot/views.jsonl"
  - "docs/方向1-运行说明.md"
  - "docs/方向1-具体方案.md"
session_ids:
  - "mnemon-review-v1-48892f76-7385-4786-bbf8-daced7ec17dc"
memory_body_ids:
  []
---

# 方向1 打分交接（修订版）

本文只记录**修订后的交接面**：目录约定、上传清单、执行命令、接口注意。500 条受控 pilot 的切分理由、数字与已知 Windows 问题见文档 `087e8fa0-2f21-491e-a39f-287f23575963`；AutoDL 部署与自然召回缺口见 `6aaec910-4a8b-45f9-a28b-e3f99fd45c0f`；pipeline 实现见 `132996c6-ba98-4196-9612-8af57e957d93`。

## 用户明确的目录约定

- `scripts\` 只放 `.py`，扁平、无子目录、无 `__pycache__`。
- CSV 等输入文件放 `data\`（`concepts.csv` 与 `cbm_concept_set_v8.csv` 同在 `data\concepts\`）。
- `results\` 只放运行产物，每个 run 一个一级目录（`results\pilot\`）。
- 运行类交付只列「需要上传的前置文件 + 要执行的命令」，不写 scp/ssh 复制与解压步骤。

据此清理：删除 `scripts\make_llm_bundle.py`、`results\llm_bundle\`（staging）、`results\llm_bundle.zip`、`results\llm_bundle_smoke.zip`、`results\smoke\`；`concepts.csv` 复制到 `data\concepts\concepts.csv`。`scripts\` 现为 8 个脚本：`analyze`、`build_pilot`、`check_llm_env`、`common`、`fake_scores`、`inspect_donors`、`score_vllm`、`validate_build`（AST_OK 8；概念表载入自检输出 `concepts 132 csv D:\dshg\data\concepts\concepts.csv`）。

**这条修订取代** `087e8fa0` 中 `llm_bundle.zip`/staging 的产物布局与 9 个脚本的清单；不再有 zip 打包环节，直接上传 5 个文件。

## 当前 pilot 产物

`results\pilot\`：`docs.jsonl`（500 docs）、`candidates.jsonl`（16,475 对）、`views.jsonl`（65,900 views，21,437,078 bytes）。gold_span_recall 0.918（1158/1262），`views_per_candidate=4.00`，`gold_controls=0`，`VALIDATION_OK`。

数据切分未变（理由见 `087e8fa0`）：gold 取 STATE **train**，文档与概念分数取 ToxiCN **train**，donor 池取 ToxiCN **test**（避免同文 donor），STATE **test** 留作后续 held-out 复核。

## AutoDL 前置文件（5 个，放同一工作目录）

1. `scripts\score_vllm.py`
2. `scripts\common.py`
3. `scripts\check_llm_env.py`
4. `data\concepts\concepts.csv`
5. `results\pilot\views.jsonl`

模型已在 `/rpt/autodl-tmp/glm-4-9b-chat`，无需上传。不要上传：`data\raw` 原始数据全集、概念分数 JSON、`D:\models` 里的 PLM。

## 执行命令（纯 python）

```bash
python check_llm_env.py --model_path /rpt/autodl-tmp/glm-4-9b-chat --views views.jsonl --concepts_csv concepts.csv
```

打印 `READY` 后再执行：

```bash
python score_vllm.py --views views.jsonl --out scores.jsonl --model_path /rpt/autodl-tmp/glm-4-9b-chat --concepts_csv concepts.csv --batch_size 128 --gpu_memory_utilization 0.85 --resume
```

打印 `MISSING` 时停止，回传 `check_llm_env.py` 输出，不要加载 9B 权重。

## 回传后本地分析

`scores.jsonl` 放到 `results\pilot\` 后：

```bash
python -B scripts\analyze.py --docs results\pilot\docs.jsonl --candidates results\pilot\candidates.jsonl --scores results\pilot\scores.jsonl --out_dir results\pilot --q 0.1 --bootstrap 500
```

输出写回 `results\pilot\`：`summary.json`、`table.csv`、`selections_per_doc.jsonl`、`selections_pooled.jsonl`、`per_doc_thresholds.jsonl`。

## 接口与注意

- `views.jsonl` 每行 `{doc_id, concept, span_id, variant, text}`，variant 为 `orig|s_d1|s_d2|sp_d1|sp_d2`；`scores.jsonl` 每行补 `{p1,p2,p3,m3,logit}`。
- `scripts\common.py` 中 `CONCEPT_JSON`/`ADJ_CSV`/`HUMAN_CSV`/`MODEL_DIR` 仍指向 FSCBM 原始绝对路径；概念表改由 `--concepts_csv` 指向 `data\concepts\concepts.csv`。
- 本地不执行 `score_vllm.py` 与 `check_llm_env.py`：本机没有可用的 torch/vLLM 环境，且默认 `--model_path` 是 AutoDL 路径，本地跑只会报缺失。
- Windows 控制台 GBK 打印 emoji 会 `UnicodeEncodeError`；`validate_build.py` 已改为 `ensure_ascii=True`（其余打印中文/emoji 的脚本同理，细节见 `087e8fa0`）。

## 后续顺序

1. `scores.jsonl` 回传后跑 `analyze.py`，看 q=0.1 的 FDR/power 与基线对比。
2. FDR pilot 通过后，用本地 `D:\models\chinese-roberta-wwm-ext` 训练 span 候选器，把自然模式（`--include_gold 0`）gold 召回从约 0.389 拉到 0.5 以上；PLM 全程本地，不占 AutoDL，也不进上传清单。
