#!/usr/bin/env bash
# Focused sweep at MAX_SEQ=16000.
# Configurable via env: NUM_STEPS (default 15), WALL_SEC (default 1800).
# Pins LoRA r=32, alpha=32, GC=none, ATTN=sdpa, batch=1, 11/11/11/11/11/11 caps.
# Varies LR x scheduler x optimizer (12 runs).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

: "${NUM_STEPS:=15}"
: "${WALL_SEC:=1800}"
: "${WARMUP_STEPS:=2}"
: "${MEM:=11,11,11,11,11,11}"
: "${GC:=none}"

LRS=("1e-4" "2e-4" "5e-4")
SCHEDS=("constant" "cosine")
OPTS=("adamw8bit" "adamw_fp32")

i=0
for lr in "${LRS[@]}"; do
  for sched in "${SCHEDS[@]}"; do
    for opt in "${OPTS[@]}"; do
      i=$((i+1))
      lr_tag=$(echo "$lr" | tr '.' 'p' | tr -d '-')
      run_name=$(printf "t%02d-16k-r32-lr%s-%s-w%s-%s" "$i" "$lr_tag" "$sched" "$WARMUP_STEPS" "$opt")
      echo "==== [$i/12] $run_name ===="
      RUN_NAME="$run_name" \
        MAX_SEQ=16000 NUM_STEPS="$NUM_STEPS" WALL_SEC="$WALL_SEC" \
        LORA_R=32 LORA_ALPHA=32 LORA_DROPOUT=0.0 \
        LR="$lr" LR_SCHEDULER="$sched" WARMUP_STEPS="$WARMUP_STEPS" WEIGHT_DECAY=0.0 \
        BETA1=0.9 BETA2=0.95 OPTIMIZER="$opt" \
        GRADIENT_CHECKPOINTING="$GC" ATTN=sdpa \
        DEVICE_MAP=sequential MAX_MEMORY_GIB="$MEM" \
        bash scripts/run_hp_experiment.sh || echo "  (run $run_name failed; continuing)"
    done
  done
done

echo "==== 16k LR/sched/opt sweep done ===="
