#!/usr/bin/env bash
# JOB-005 launcher: axis 05 best-of-N exploratory variant.
# Single 4090 (default index 2 per user directive, override via CUDA_VISIBLE_DEVICES).
# Generates N=8 samples per prompt at T=0.7, picks majority-vote of \boxed{} answer.
# Tests on BASE 4B FP8 (no adapter) to isolate sampling-vs-greedy effect.
set -euo pipefail

cd "$(dirname "$0")/../.."

export PATH="$HOME/.local/bin:$PATH"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID

OUT=equation_numeric_guess_plan/runs/05_inference_time/bestofN_8_majority_vote
mkdir -p "$OUT"

for split in holdout_real synthetic_seen_operator synthetic_unseen_operator_family; do
  echo "=== JOB-005: best-of-N=8 on $split ==="
  uv run python equation_numeric_guess_plan/scripts/eval_bestofN.py \
    --split "equation_numeric_guess_plan/eval/${split}.csv" \
    --out-json "$OUT/eval_${split}.json" \
    --exp-id "S05-${split}" \
    --model nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8 \
    --n-samples 8 \
    --temperature 0.7 \
    --max-new-tokens 1024 \
    --aggregator majority \
    --gpu-memory-utilization 0.85 \
    --max-model-len 4096 \
    2>&1 | tee -a "$OUT/run.log"
  echo
done

echo "=== JOB-005 DONE — JSONs in $OUT/ ==="
