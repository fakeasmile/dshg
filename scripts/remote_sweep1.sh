#!/bin/bash
# Remote sweep for TBC support modes.  Sequential to keep the 32GB card clean.
set -u
cd /root/autodl-tmp/dshg
source /root/miniconda3/etc/profile.d/conda.sh
conda activate toxic_env
export PYTHONIOENCODING=utf-8
export TOKENIZERS_PARALLELISM=false
BB=/root/autodl-tmp/models/chinese-roberta-wwm-ext
OUT=results/tbc
mkdir -p "$OUT"

run () {
  local tag=$1; shift
  echo "=== $tag  $(date +%H:%M:%S) ==="
  python scripts/tbc_train.py --backbone "$BB" --tag "$tag" --out_dir "$OUT" "$@" 2>&1 | grep -E "epoch|BEST|Error|Traceback" 
}

run iso_sup_K256   --mode isolate    --extra none   --n_named 132 --concept_w 0.5 --K 256 --epochs 8 --bs 32
run ctx_sup_K256   --mode contextual --extra none   --n_named 132 --concept_w 0.5 --K 256 --epochs 8 --bs 32
run glo_sup_K256   --mode global     --extra none   --n_named 132 --concept_w 0.5 --K 256 --epochs 8 --bs 32
run iso_nosup_K256 --mode isolate    --extra none   --n_named 0   --K 256 --epochs 8 --bs 32
run iso_oracle_K256 --mode isolate   --extra llm132 --n_named 0   --K 256 --epochs 8 --bs 32
run iso_sup_K384   --mode isolate    --extra none   --n_named 132 --concept_w 0.5 --K 384 --epochs 8 --bs 32
echo "=== ALL DONE $(date +%H:%M:%S) ==="
