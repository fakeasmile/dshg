---
id: "087e8fa0-2f21-491e-a39f-287f23575963"
title: "方向1 pilot 落地：scripts/results 重排、500 条受控切分与 AutoDL 打分交接"
description: "记录 2026-12 这次重排后的最终工程状态：扁平 scripts/ 与 results/ 布局、500 条受控 pilot 的数据切分理由（STATE train gold、ToxiCN test donor、STATE test 留作 held-out）、实际产物数字、bundle/回传/分析命令与 Windows 已知问题；衔接 pipeline 文档 132996c6 与部署文档 6aaec910。"
status: "active"
created_at: "2026-12-06T04:07:17.271Z"
updated_at: "2026-12-06T04:07:17.271Z"
content_hash: "d915d5703bdd5ad8c186714fc7c39555588bbb7c0c03f31468d9eed40b6f9217"
source_paths:
  - "scripts/build_pilot.py"
  - "scripts/score_vllm.py"
  - "scripts/analyze.py"
  - "scripts/validate_build.py"
  - "scripts/make_llm_bundle.py"
  - "docs/方向1-运行说明.md"
  - "docs/方向1-具体方案.md"
session_ids:
  - "mnemon-review-v1-1c92f123-4f49-4b05-8ed9-52ce0638a063"
memory_body_ids:
  []
---

# 方向1 pilot 落地状态（重排后）

## 状态

FDR 概念—片段 pilot 已在本地完成「构建 + 校验 + 打包」，**未调用 LLM/PLM**：`score_vllm.py` 与 `check_llm_env.py` 都没有执行，GLM-4-9B 打分仍待 AutoDL。旧 `src/`、`tools/`、`experiments/`、`dist/` 已删除，旧结果作废；本文描述重排后的最终状态。既有文档 `132996c6-ba98-4196-9612-8af57e957d93`（pipeline 实现/口径）与 `6aaec910-4a8b-45f9-a28b-e3f99fd45c0f`（AutoDL 部署）保留作历史，但其中的 `src/fdr_concept_span`、`tools/`、`dist/` 路径已不再对应实际文件。

## 目录布局

```
D:\dshg\
├── scripts\      # 9 个 .py 全部扁平：common / build_pilot / score_vllm / analyze /
│                 # validate_build / fake_scores / inspect_donors / make_llm_bundle / check_llm_env
├── results\      # 每个 run 一个一级目录：smoke\、pilot\、llm_bundle.zip、llm_bundle\（staging）
├── docs\         # 方向1-运行说明.md、方向1-具体方案.md 等
└── data\
```

脚本改为相对 `scripts/` 目录以 `sys.path` 引入 `common`；`results\llm_bundle\` 只是 zip 解压 staging，可改的工作脚本只在 `scripts\`。

## 500 条受控 pilot 的数据切分（关键决定）

最初把 STATE test 的 gold 映射到 ToxiCN test，只有 353 条匹配、190 条约可用，凑不够 500。最终方案以「不训练模型、不泄漏标签」为约束：

- gold：STATE **train** 的 span（ToxiCN train 文档上）；
- 概念分数 / 文档：ToxiCN **train**，可用 1,237 条；
- donor 池：ToxiCN **test**，避免同文 donor；
- STATE **test**（1,605 条 state_contents，其中 1,237 在 train、353 在 test）整段保留给后续 held-out 检查，这次不碰。

该顺序等价于「先定训练侧受控 pilot 主判据，再在独立 test 上复核」，后续若改 split 需重新 build 并同步 bundle。

## 实际产物与数字

| 运行 | docs | pairs | views | gold_span_recall | skipped_without_control |
|---|---|---|---|---|---|
| smoke（`results\smoke`） | 5 | 175 | 700 | 1.000 (11/11) | 7 |
| pilot（`results\pilot`） | 500 | 16,475 | 65,900 | 0.918 (1158/1262) | 1,112 |

- 两次都 `views_per_candidate=4.00`、`unique_view_keys` 与候选数一致、`gold_controls=0`、`VALIDATION_OK`；`avg_candidates≈6.6`。
- pilot 的 `views.jsonl` 为 21,437,078 bytes；`build_pilot.py` 加载 132 概念、9,600 条 concept records、9,600 条 toxicn、6,424 条 STATE train contents、508 lexicon words，donor 池 100 keys。
- 生成的上传包 `results\llm_bundle.zip` 含 `views.jsonl`、`score_vllm.py`、`common.py`、`concepts.csv`、`check_llm_env.py`、`run_autodl.sh`、`MANIFEST.txt`。

### 合成分数 smoke（仅验证代码路径，不是科学结果）

`fake_scores.py` 在 5 文档 smoke 上：q=0.1 时 FDR 0.133、power 0.929、AUROC 1.0；top-k 与 random 基线 FDR 0.520 / 0.533；null_mean 0.002、null_sd 0.026；删除效应 cohen_d≈1.85–1.86。合成数据偏乐观，不要引用为结论。

## 交接命令

```powershell
scp results\llm_bundle.zip root@<autodl-host>:/rpt/autodl-tmp/
ssh root@<autodl-host> "cd /rpt/autodl-tmp && rm -rf llm_bundle && unzip -o llm_bundle.zip -d llm_bundle && cd llm_bundle && bash run_autodl.sh"
scp root@<autodl-host>:/rpt/autodl-tmp/llm_bundle/scores.jsonl results\pilot\scores.jsonl
conda activate toxicnew
python -B scripts\analyze.py --docs results\pilot\docs.jsonl --candidates results\pilot\candidates.jsonl --scores results\pilot\scores.jsonl --out_dir results\pilot --q 0.1 --bootstrap 500
```

`run_autodl.sh` 先跑 `check_llm_env.py`，只有 `READY` 才加载 9B 模型；输出 `MISSING` 时不要继续。分析产物写回 `results\pilot\`（`summary.json`、`table.csv`、`selections_per_doc.jsonl` 等）。

## 已知问题与注意

- **Windows 控制台 GBK**：`validate_build.py` 打印含 emoji 的示例 JSON 会 `UnicodeEncodeError: 'gbk' codec`。已改为 `ensure_ascii=True` 并重定向到文件；其它打印中文/emoji 的脚本同理，勿只依赖 `PYTHONIOENCODING`。
- **沙箱写权限**：本地直接写 `results\...` 曾被 DSH workspace-write 沙箱拒绝（`PermissionError: WinError 5/13`），需用获批的 wider sandbox 模式重试；`results\smoke\.keep` 用于占位空目录。
- `results\llm_bundle_smoke.zip` 是 5 条 smoke 的旧包，正式上传只用 `results\llm_bundle.zip`；删除旧包时曾遇 `Access denied`，不影响流程。
- 本地 `toxicnew`（`D:\miniconda3\envs\toxicnew\python.exe`，3.10.20）可跑 build/analyze 的 AST 与 smoke；`D:\models\chinese-roberta-wwm-ext` 的 PLM 这次没有使用。
- 自然模式（`--include_gold 0`）gold 召回约 0.39 < 0.5，仍不能当主表；受控 pilot 通过后再用本地 PLM 训 span 候选器提召回，不占 AutoDL、不进 bundle。
