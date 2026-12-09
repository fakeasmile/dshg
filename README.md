# GR-MSCB / CCF: Concept Bottleneck + LLM for TOXICN

Research project on Chinese hate-speech detection with concept bottlenecks and a black-box LLM. The final system is **GR-MSCB** (single interpretable CBM) fused with a Qwen3-4B classifier via **Calibrated Concept Fusion (CCF)**.

**Start here for exact reproduction: [REPRODUCE_0.8523.md](REPRODUCE_0.8523.md).** It contains a deterministic no-GPU path that reproduces the reported 0.8523357734 test Macro-F1 from saved predictions, plus the full retraining path.

## Key results

| Setting | Model | Macro-F1 |
|---|---|---:|
| Official TOXICN test | Qwen3-4B | 0.8384 |
| Official TOXICN test | Global distilled CBM | 0.8279 |
| Official TOXICN test | **GR-MSCB (single)** | **0.8406** |
| Official TOXICN test | **CCF fusion** | **0.8523** |
| Clean held-out (official val 960) | **CCF fusion** | **0.8406** |
| Internal CBM holdout | GR-MSCB | 0.8186 |

- CCF vs LLM on official test: Δ=+0.0138, 95% CI [0.0034, 0.0247], McNemar p=0.0118.
- Clean held-out fusion: 95% CI [0.8168, 0.8625], p=0.152 (n=960, not significant).
- GR-MSCB vs global distilled CBM: +0.0127, p=0.014.

**Important:** the official test was evaluated multiple times during development; strict test-once does not hold. The clean held-out result is the more honest 0.84 evidence, but it is not significant at n=960.

## Architecture

GR-MSCB trains four concept subspaces `c_t = W_{c,t} z` with a topic gate:

```
g = softmax(W_g h_cls)
c = sum_t g_t c_t
logits = f(c)
```

At inference the gate is dropped and subspaces are averaged:

```
c = (1/4) sum_t c_t
logits = f(c)
```

The final classifier sees only `c`; no residual path. The gate is a training-time regularizer, not an inference router.

CCF temperature-calibrates the LLM and GR-MSCB on held-out data, averages their probabilities 50/50, and selects the threshold on held-out data. A conformal certificate provides selective risk control.

## Paper

- `paper/main_acl.pdf` — ACL review format, 5 pages, with appendix, proofs, and figures.
- `paper/main.pdf` — 8-page article version.
- `paper/method_zh.pdf` — **中文方法论论文（8 页）**，从数据划分到模型结构、训练、推理与复现。
- `paper/method_zh.tex` — Chinese LaTeX source.
- `paper/main_acl.tex`, `paper/main.tex`, `paper/references.bib`.
- `paper/figures/reliability.png`, `paper/figures/coverage_risk.png`.

## Docs

- `docs/RESULTS.md` — all result tables, clean held-out evaluation, ablations, reproduction commands.
- `docs/STATUS.md` — current status and limitations.
- `docs/CCD-理论.md` — theory: sufficiency bound, Brier identity, CRC, variance decomposition.
- `docs/PAPER-CCF-OUTLINE.md` — paper outline and reviewer Q&A.
- `docs/FAILED-EXPERIMENTS.md` — archived negative results, kept for audit; failed artifacts are outside the workspace in `D:\dshg_archive_20261207`.

## Code map

- `scripts/train_llm_lora_classify.py` — Qwen3-4B LoRA classifier (user-run on AutoDL).
- `scripts/eval_llm_classifier.py` — LLM inference.
- `scripts/build_llm_classification_data.py` — LLM train/val/test JSONL.
- `scripts/xcbm_stage1.py` — X-CBM / GR-MSCB training (`--topic_conditioned`, `--uniform_subspaces`, `--teacher_train`).
- `scripts/eval_final.py` — CBM test evaluation (`--uniform_gate`).
- `scripts/eval_tc_oracle.py` — uniform/oracle gate evaluation.
- `scripts/calibrate_fusion.py` — CCF calibration/fusion.
- `scripts/cleanval_fusion.py` — clean held-out fusion.
- `scripts/certified_fusion.py` — conformal certificate.
- `scripts/verify_results.py` — verifies reported numbers against artifacts.

## Reproduction (exact, local, no GPU)

```bash
conda activate toxicnew
python scripts/verify_results.py
python scripts/calibrate_fusion.py --llm_val results/llm_classifier/val_predictions.jsonl --llm_test results/llm_classifier/test_pred.jsonl --cbm_val results/final_mscb_uniform/val_predictions.jsonl --cbm_test results/final_mscb_uniform/test_predictions.jsonl --out results/fusion/reproduce_0.8523.json
python scripts/certified_fusion.py --val results/fusion/calibrated_mscb_val_predictions.jsonl --test results/fusion/calibrated_mscb_test_predictions.jsonl --threshold 0.435 --out results/certified/fusion_mscb_certificate.json
```

Full retraining (LLM + GR-MSCB) is documented in [REPRODUCE_0.8523.md](REPRODUCE_0.8523.md) and `docs/RESULTS.md`; LLM steps run on AutoDL with `/root/autodl-tmp/Qwen3-4B`.

## Artifacts

- `results/xcbm_tc/K128_R64/best.pt` — GR-MSCB checkpoint.
- `results/final_mscb_uniform/{val,test}_predictions.jsonl` — uniform inference.
- `results/fusion/calibrated_mscb.json` — CCF metrics.
- `results/fusion/cleanval_mscb.json` — clean held-out CCF.
- `results/certified/fusion_mscb_certificate.json` — certificate.

## Limitations

- Official test reused; strict hold-out not achieved.
- CBM single-model clean generalization ~0.82; 0.84 comes from fusion.
- Concepts are 128-d and unnamed; NEC/OIS/NIS/completeness are not directly applicable.
- Certificate is selective, not full-coverage.
- Theory is application-level, not a NeurIPS-level new theorem.
