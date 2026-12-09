#!/bin/bash
# Remote sweep 2: support-mode comparison with the hierarchical (sentence+clause) bank.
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
  python scripts/tbc_train.py --backbone "$BB" --tag "$tag" --out_dir "$OUT" --epochs 6 --bs 32 "$@" 2>&1 | grep -vE "^$"
}

run hier_sup     --mode hier --k_sent 132 --K 388 --extra none --n_named 132 --concept_w 0.5
run hier_nosup   --mode hier --k_sent 132 --K 388 --extra none --n_named 0
run iso_sup      --mode isolate --K 256 --extra none --n_named 132 --concept_w 0.5
run ctx_sup      --mode contextual --K 256 --extra none --n_named 132 --concept_w 0.5
run glo_sup      --mode global --K 256 --extra none --n_named 132 --concept_w 0.5
echo "=== ALL DONE $(date +%H:%M:%S) ==="
