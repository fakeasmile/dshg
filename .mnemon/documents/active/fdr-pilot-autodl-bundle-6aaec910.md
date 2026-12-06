---
id: "6aaec910-4a8b-45f9-a28b-e3f99fd45c0f"
title: "FDR 概念—片段 pilot：AutoDL 打分部署与环境切分（bundle 清单、召回缺口）"
description: "记录本地 Windows 与 AutoDL 32G 的分工、LLM 打分 bundle 的内容/打包/回传流程、score_vllm 预检接口、本机 torch DLL 故障，以及自然模式 gold 召回 0.389 的实测缺口与后续顺序；衔接 pipeline 文档 132996c6。"
status: "active"
created_at: "2026-12-06T03:51:36.151Z"
updated_at: "2026-12-06T03:51:36.151Z"
content_hash: "3a9a860ae61c94f80cb77255ccfaf35b026b3df8fc6c0034e1fcb8f42480e60f"
source_paths:
  - "src/fdr_concept_span/README.md"
  - "src/fdr_concept_span/common.py"
  - "src/fdr_concept_span/score_vllm.py"
  - "src/fdr_concept_span/build_pilot.py"
  - "tools/make_llm_bundle.py"
  - "tools/check_llm_env.py"
session_ids:
  - "mnemon-review-v1-5de67f1b-9429-42ae-82ae-fb7fae762613"
memory_body_ids:
  []
---

# 背景

概念—片段 FDR pilot 的候选生成/统计可在本机（Windows，`D:\dshg`）完成，但真实 GLM-4-9B 打分的 vLLM 环境只在 AutoDL 32G 机器上。本文记录两机分工、打分 bundle 的边界与实测召回缺口。pipeline 接口、6 个已修 bug、合成分数与 Day 7 判据见既有文档 `132996c6-ba98-4196-9612-8af57e957d93`；研究方案见 `8006d657-75ce-48c6-a1a8-5aa998a629b3`。

# 环境切分（已写进 common.py 默认值）

| 用途 | 路径 | 位置 |
|---|---|---|
| GLM-4-9B-Chat（vLLM 打分） | `/rpt/autodl-tmp/glm-4-9b-chat` | AutoDL，已在机器上，不打包 |
| 本地 PLM（候选生成/蒸馏，尚未接入） | `D:\models\chinese-roberta-wwm-ext` | 本机，不上 AutoDL |
| 工作目录 | `D:\dshg` | 本机 |

`common.py` 新增 `LLM_MODEL_PATH`（AutoDL 路径）与 `LOCAL_PLM_PATH`（本地 PLM）。`score_vllm.py` 默认 `--model_path` 指向 AutoDL 路径，并新增 `--concepts_csv` 与 `--check` 预检。

# LLM bundle：只打包打分必需文件

`tools/make_llm_bundle.py` 生成 bundle（`--pilot_dir` 取某个实验目录，`--out` 出 zip）：

- 打包：`views.jsonl`、`score_vllm.py`、`common.py`、`concepts.csv`（从形容词 CSV 复制的 132 概念名+定义）、`check_llm_env.py`、`run_autodl.sh`、`MANIFEST.txt`（大小、SHA256、运行命令）。
- 不打包：`data\raw\*`（ToxiCN/STATE/lexicon）、概念分数 JSON（仅本地分析用）、`D:\models` 的 PLM、`build_pilot.py`、`analyze.py`。
- 回传：只回 `scores.jsonl` 到本地 `experiments\...\pilot\scores.jsonl`，`analyze.py` 在本地跑。

smoke20 实测：2,760 views → 854,688 bytes 的 `views.jsonl`，6 个文件，`dist\llm_bundle_smoke.zip`（staging `dist\llm_bundle`）。`run_autodl.sh` 的顺序是 `check_llm_env.py` → `score_vllm.py --concepts_csv concepts.csv --resume`（batch 128、gpu_memory_utilization 0.85，`MODEL_PATH` 可用环境变量覆盖）。

上传/运行模板：

```bash
scp dist/llm_bundle.zip root@<autodl-host>:/rpt/autodl-tmp/
ssh root@<autodl-host> "cd /rpt/autodl-tmp && rm -rf llm_bundle && unzip -o llm_bundle.zip -d llm_bundle && cd llm_bundle && bash run_autodl.sh"
```

# 预检与已知环境故障

- `tools/check_llm_env.py` 只验证文件、tokenizer、level token 与 prompt 长度，**不加载 9B 权重**；在 AutoDL 上期望输出 `READY`。
- 本地 Windows 跑 `score_vllm.py --check` 会报 `model directory missing; torch missing; transformers missing; vllm missing`——这是预期（路径是 AutoDL 的）。
- 本机 `torch` 目前有 `OSError [WinError 1114] ... c10.dll` 加载失败，`transformers` 一并不可用；因此**本地 PLM 训练要换一个能加载 torch 的环境**，但不影响 AutoDL 上的 vLLM 打分。

# gold 召回缺口（决定下一步顺序）

`build_pilot.py` 当前候选来源是 lexicon / clause / random + gold，**尚未接 PLM 梯度候选**。50 文档自然模式实测：

| 运行 | docs | pairs | views | gold_span_recall | skipped_without_control |
|---|---|---|---|---|---|
| nat50（`--include_gold 0`） | 50 | 1,825 | 7,300 | 0.381 (8/21) | 32 |
| nat50b（调整候选后） | 50 | 1,720 | 6,880 | 0.389 (7/18) | 17 |
| ctrl3b（受控，含 gold） | 3 | 120 | 480 | 1.000 (9/9) | 0 |

结论与顺序：

1. 受控 pilot（`--include_gold 1 --gold_candidates 4`）召回 1.0，FDR 校准可直接测，先用 500 文档跑通主判据。
2. 自然模式召回 0.389 < 0.5，不能直接当主表；若受控 pilot 通过，再用本地 `D:\models\chinese-roberta-wwm-ext` 训练 span 候选器（ToxiCN 分类器 → 梯度显著片段）把自然召回拉到 0.5 以上，并在自然运行报告 `candidate_recall`。
3. PLM 候选器完全本地、不占 AutoDL，也不进 bundle。

# 运行顺序与 Day 7 判据

1. 本地 build 500 条受控 pilot：`build_pilot.py --n_docs 500 --max_concepts 5 --max_candidates 8 --gold_candidates 4 --include_gold 1 --out_dir experiments\fdr_concept_span\pilot`
2. `make_llm_bundle.py --pilot_dir experiments\fdr_concept_span\pilot --out dist\llm_bundle.zip`
3. 上传、解压、`bash run_autodl.sh`，回传 `scores.jsonl`
4. 本地 `analyze.py ... --q 0.1 --bootstrap 500`

Day 7 只看两点：`diagnostics.null_mean` 是否在 ±0.2 sd 内；q=0.1 时 `method.per_doc.fdr ≤ 0.15` 且 `power_span ≥ 0.4`。两者不过就不扩数据，按研究方案换 donor/对照或转方向 2。
