#!/usr/bin/env bash
# Screening sweep at MAX_SEQ=2048: LR x scheduler x optimizer
# Pins LoRA r=32, alpha=32, GC=none, ATTN=sdpa, batch=1, 11/11/11/11/11/11 caps.
# 12 runs, ~5 min each, ~60 min total.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

LRS=("1e-4" "2e-4" "5e-4")
SCHEDS=("constant" "cosine")
OPTS=("adamw8bit" "adamw_fp32")

i=0
for lr in "${LRS[@]}"; do
  for sched in "${SCHEDS[@]}"; do
    for opt in "${OPTS[@]}"; do
      i=$((i+1))
      # Compact name; keep tags consistent for parsing
      lr_tag=$(echo "$lr" | tr '.' 'p' | tr -d '-' )
      run_name=$(printf "s%02d-r32-lr%s-%s-w5-%s" "$i" "$lr_tag" "$sched" "$opt")
      echo "==== [$i/12] $run_name ===="
      RUN_NAME="$run_name" \
        MAX_SEQ=2048 NUM_STEPS=30 WALL_SEC=900 \
        LORA_R=32 LORA_ALPHA=32 LORA_DROPOUT=0.0 \
        LR="$lr" LR_SCHEDULER="$sched" WARMUP_STEPS=5 WEIGHT_DECAY=0.0 \
        BETA1=0.9 BETA2=0.95 OPTIMIZER="$opt" \
        GRADIENT_CHECKPOINTING=none ATTN=sdpa \
        DEVICE_MAP=sequential MAX_MEMORY_GIB="11,11,11,11,11,11" \
        bash scripts/run_hp_experiment.sh || echo "  (run $run_name failed; continuing)"
    done
  done
done

echo "==== screening done; results.md updated after each run ===="
