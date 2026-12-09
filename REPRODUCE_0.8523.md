# Reproduce TOXICN test Macro-F1 0.8523

This document is self-contained. It reproduces the reported result:

- Dataset: TOXICN official test, 2,411 samples.
- Model: Qwen3-4B LoRA classifier + GR-MSCB (4 concept subspaces, uniform inference), temperature-calibrated 50/50 fusion.
- Reported result: **Macro-F1 0.852335773401413**, accuracy 0.8535877229365408, AUC 0.9288026962357908.
- Fusion threshold: **0.435**, selected on the 960-sample validation split.
- Temperatures: LLM **1.8802972564492733**, CBM **2.7644374002342142**.

**Protocol note:** the official test was used during development, so 0.8523 is a development/final-comparison score, not a strict test-once result. The exact score can be reproduced from the saved predictions without retraining.

---

## 1. Fast exact reproduction (no GPU, no LLM)

This path is deterministic and reproduces the exact reported number from the saved prediction files. It is the recommended verification path.

### Environment

```bash
conda activate toxicnew
```

Required Python packages: `numpy`, `scipy`, `scikit-learn`. No GPU or model download is needed.

### Files used

```
results/llm_classifier/val_predictions.jsonl
results/llm_classifier/test_pred.jsonl
results/final_mscb_uniform/val_predictions.jsonl
results/final_mscb_uniform/test_predictions.jsonl
scripts/calibrate_fusion.py
```

Each JSONL row has `content`, `label`, `prob` (the LLM files use `text` instead of `content`; the script handles both).

### Command

```bash
python scripts/calibrate_fusion.py --llm_val results/llm_classifier/val_predictions.jsonl --llm_test results/llm_classifier/test_pred.jsonl --cbm_val results/final_mscb_uniform/val_predictions.jsonl --cbm_test results/final_mscb_uniform/test_predictions.jsonl --out results/fusion/reproduce_0.8523.json
```

### Expected output

The command prints a JSON object. The relevant fields are:

```json
{
  "temperature_llm": 1.8802972564492733,
  "temperature_cbm": 2.7644374002342142,
  "test": {
    "fusion_cal": {
      "val_threshold": 0.435,
      "test_f1_at_val_threshold": 0.852335773401413,
      "test_auc": 0.9288026962357908,
      "test_accuracy": 0.8535877229365408
    }
  }
}
```

It also writes:

```
results/fusion/reproduce_0.8523_test_predictions.jsonl
results/fusion/reproduce_0.8523_val_predictions.jsonl
```

### Whole-project sanity check

```bash
python scripts/verify_results.py
```

Expected: every row `ok=True` and final line `ALL_OK`.

---

## 2. From-scratch reproduction

This path retrains both models. Exact reproduction of the last decimal is not guaranteed because GPU kernels, cuDNN, and the LLM training script are not bitwise deterministic. The saved adapter/checkpoint/predictions in Section 1 are the authoritative artifacts.

### 2.1 Data

Expected input files:

```
data/raw/TOXICN/train.json          # 9,600 rows, fields: content, toxic, topic, ...
data/raw/TOXICN/test.json           # 2,411 rows, same fields
data/raw/STATE-ToxiCN/train.json    # span annotations used by X-CBM
data/raw/STATE-ToxiCN/test.json
```

Build the LLM classification files:

```bash
python scripts/build_llm_classification_data.py
```

Expected:

```
data/llm_classification/train.jsonl   # 8,640 rows, fields: text, label
data/llm_classification/val.jsonl     #   960 rows
data/llm_classification/test.jsonl    # 2,411 rows
```

Split: stratified 90/10 on `toxic`, seed 2026. The same 8,640/960 split is used by the CBM.

### 2.2 Train the Qwen3-4B classifier (AutoDL)

Prerequisite model: Qwen3-4B-Instruct-2507, non-FP8, at `/root/autodl-tmp/Qwen3-4B`.

```bash
python scripts/train_llm_lora_classify.py --train data/llm_classification/train.jsonl --val data/llm_classification/val.jsonl --model_path /root/autodl-tmp/Qwen3-4B --out_dir results/llm_classifier --epochs 3 --batch_size 4 --grad_accum 4 --lr 1e-4 --head_lr 1e-3 --max_length 256 --lora_r 16 --lora_alpha 32 --lora_dropout 0.05 --pooling last
```

Reference validation F1: **0.8289295744776219**.  
Reference test F1: **0.8384030391978021**.

The provided adapter config is `results/llm_classifier/adapter/adapter_config.json`: LoRA r=16, alpha=32, dropout=0.05, `target_modules = [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]`, `peft_version=0.22.0`.

### 2.3 LLM inference

```bash
python scripts/eval_llm_classifier.py --input data/llm_classification/train.jsonl --out results/llm_classifier/train_pred.jsonl --base_model /root/autodl-tmp/Qwen3-4B --adapter results/llm_classifier/adapter --head results/llm_classifier/head.pt --batch_size 8 --max_length 256 --pooling last
python scripts/eval_llm_classifier.py --input data/llm_classification/val.jsonl --out results/llm_classifier/val_predictions.jsonl --base_model /root/autodl-tmp/Qwen3-4B --adapter results/llm_classifier/adapter --head results/llm_classifier/head.pt --batch_size 8 --max_length 256 --pooling last
python scripts/eval_llm_classifier.py --input data/llm_classification/test.jsonl --out results/llm_classifier/test_pred.jsonl --base_model /root/autodl-tmp/Qwen3-4B --adapter results/llm_classifier/adapter --head results/llm_classifier/head.pt --batch_size 8 --max_length 256 --pooling last
```

Output rows: `text`, `label`, `prob`.

### 2.4 Train GR-MSCB

Prerequisite: Chinese RoBERTa-wwm-ext at a local path. The command below uses `D:/models/chinese-roberta-wwm-ext`; replace it with your path.

```bash
python scripts/xcbm_stage1.py --K 128 --R 64 --no_residual --topic_conditioned --gate_weight 0.1 --teacher_train results/llm_classifier/train_pred.jsonl --teacher_weight 0.5 --epochs 6 --batch_size 8 --grad_accum 4 --lr 2e-5 --head_lr 1e-3 --span_weight 0.3 --seed 2026 --val_ratio 0.1 --model_path D:/models/chinese-roberta-wwm-ext --out_dir results/xcbm_tc
```

What this trains:

- 4 topic-conditioned concept subspaces (`W_c_topics[0..3]`, K=128);
- topic gate supervised by TOXICN `topic` with weight 0.1;
- LLM soft-label distillation with weight 0.5;
- span attention supervized by STATE spans with weight 0.3;
- final classifier uses only the concept vector `c`; no residual.

Expected reference metrics for the gate model: validation F1 **0.8311**, test F1 **0.8345** (gate inference). The 0.8523 result uses **uniform inference**, not gate inference.

### 2.5 Uniform inference (critical step)

The reported CBM is the same checkpoint with the topic gate removed at inference: zero the gate weights/bias, so the four subspaces are averaged uniformly.

```bash
python scripts/eval_tc_oracle.py --ckpt results/xcbm_tc/K128_R64/best.pt --uniform_gate --save_dir results/final_mscb_uniform --out results/xcbm_analysis/tc_uniform.json
```

Expected reference:

```json
{
  "val_f1": 0.8302413210438762,
  "threshold": 0.475,
  "test_f1": 0.8405760520425366,
  "test_auc": 0.9078249932000403
}
```

Outputs:

```
results/final_mscb_uniform/val_predictions.jsonl
results/final_mscb_uniform/test_predictions.jsonl
```

The script uses `data/raw/TOXICN/train.json` (9,600) split 8,640/960 with seed 2026 and `data/raw/TOXICN/test.json` (2,411). Do not pass a different split.

### 2.6 Calibration + fusion

```bash
python scripts/calibrate_fusion.py --llm_val results/llm_classifier/val_predictions.jsonl --llm_test results/llm_classifier/test_pred.jsonl --cbm_val results/final_mscb_uniform/val_predictions.jsonl --cbm_test results/final_mscb_uniform/test_predictions.jsonl --out results/fusion/calibrated_mscb.json
```

Expected:

```json
{
  "temperature_llm": 1.8802972564492733,
  "temperature_cbm": 2.7644374002342142,
  "test": {
    "fusion_cal": {
      "val_threshold": 0.435,
      "test_f1_at_val_threshold": 0.852335773401413,
      "test_auc": 0.9288026962357908,
      "test_accuracy": 0.8535877229365408
    }
  }
}
```

### 2.7 Certificate (optional)

```bash
python scripts/certified_fusion.py --val results/fusion/calibrated_mscb_val_predictions.jsonl --test results/fusion/calibrated_mscb_test_predictions.jsonl --threshold 0.435 --out results/certified/fusion_mscb_certificate.json
```

---

## 3. Exact split and data rules

- TOXICN train: 9,600; test: 2,411.
- Split train into 8,640 train / 960 validation: stratified by `toxic`, seed 2026, no k-fold.
- Test is **not** used in training or threshold/temperature fitting.
- LLM input: `content`/`text` only, tokenizer max length 256, last non-pad token pooled.
- CBM input: tokenizer max length 128; STATE spans mapped by exact `content`; 5,518/8,640 training samples have spans; others are label-only.
- CBM inference: `--uniform_gate`; gate weights/bias zeroed, four subspaces averaged.
- Fusion: arithmetic mean of the two temperature-scaled probabilities; threshold 0.435 chosen on the 960 validation split.
- Text alignment: no duplicate `content` in TOXICN train/test, so joining by text is safe.

## 4. Expected numbers summary

| Stage | Metric | Value |
|---|---|---:|
| LLM | val F1 | 0.8289295744776219 |
| LLM | test F1 | 0.8384030391978021 |
| GR-MSCB uniform | val F1 | 0.8302413210438762 |
| GR-MSCB uniform | test F1 | 0.8405760520425366 |
| CCF | val F1 | 0.840169180745767 |
| **CCF** | **test F1** | **0.852335773401413** |
| CCF | test AUC | 0.9288026962357908 |
| CCF | threshold | 0.435 |

## 5. Artifact SHA256

Use these to confirm the exact prediction/checkpoint files before running the fast path:

```
D6AFB084C38E4373795E7CB125A4A2AFBBB7DF05B702B60FE002B2703527B4EA  results/llm_classifier/val_predictions.jsonl
236FF5CF370DBF01ED95B3158E6FDBF447F5B3894E9E773E21CFB69BE60F1B15  results/llm_classifier/test_pred.jsonl
3A2E6740CF994D7C277FF23842AB9303CCB6E7B5A27A4C935622AAF59434BD5D  results/final_mscb_uniform/val_predictions.jsonl
2423C88F34794B0F6C008D21A967849671B14D201923BC9AEC3BF437D890C74A  results/final_mscb_uniform/test_predictions.jsonl
D1FD9E482DA97416475E635FDA8B7A36D351AA35567488527A7A9413E602F625  results/llm_classifier/head.pt
5E5D50056EC8F6FFB8D12F2E4B8D30D2B028D5C91F157BE1696A649019369337  results/xcbm_tc/K128_R64/best.pt
```

On PowerShell:

```powershell
Get-FileHash results/llm_classifier/val_predictions.jsonl, results/llm_classifier/test_pred.jsonl, results/final_mscb_uniform/val_predictions.jsonl, results/final_mscb_uniform/test_predictions.jsonl -Algorithm SHA256
```

## 6. Troubleshooting

- `No module named peft`: the LLM adapter was saved with `peft 0.22.0`; install a compatible PEFT/transformers pair on the LLM machine.
- `AutoModel` / `hidden_size` error on Qwen3.5: use the provided Qwen3-4B path; the script also supports Qwen3.5 via `text_config`.
- CUDA OOM: reduce `--batch_size` to 2; keep gradient accumulation to preserve effective batch size.
- RoBERTa path: `--model_path` must point to a local `chinese-roberta-wwm-ext` directory with `config.json`, `vocab.txt`, and weights.
- If retraining produces ±0.1–0.3 F1 differences, use the provided checkpoint `results/xcbm_tc/K128_R64/best.pt` and predictions in Section 1 for the exact reported score.
- Do not tune any hyperparameter on the test set; the reproduction path is fixed.

## 7. Key files

```
data/raw/TOXICN/train.json
data/raw/TOXICN/test.json
data/raw/STATE-ToxiCN/train.json
data/raw/STATE-ToxiCN/test.json
data/llm_classification/{train,val,test}.jsonl

results/llm_classifier/{adapter,head.pt,train_pred.jsonl,val_predictions.jsonl,test_pred.jsonl}
results/xcbm_tc/K128_R64/best.pt
results/final_mscb_uniform/{val_predictions.jsonl,test_predictions.jsonl}
results/fusion/calibrated_mscb.json
results/fusion/calibrated_mscb_test_predictions.jsonl
results/certified/fusion_mscb_certificate.json

scripts/build_llm_classification_data.py
scripts/train_llm_lora_classify.py
scripts/eval_llm_classifier.py
scripts/xcbm_stage1.py
scripts/eval_tc_oracle.py
scripts/calibrate_fusion.py
scripts/certified_fusion.py
scripts/verify_results.py
```
