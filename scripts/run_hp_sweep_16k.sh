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
# GC=hf is required for MAX_SEQ=16000 with full lm_head LoRA: HF backward
# pipeline keeps activations across 6 GPUs and the lm_head LoRA forward
# alone is ~12-15 GB at this MAX_SEQ.
: "${GC:=hf}"
# CCE (simple_hf_loss=0) avoids materializing [seq, vocab] logits — required
# at MAX_SEQ=16000 since the HF loss path peaks at ~28 GB on the lm_head shard.
: "${SIMPLE_HF_LOSS:=0}"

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
        GRADIENT_CHECKPOINTING="$GC" ATTN=sdpa SIMPLE_HF_LOSS="$SIMPLE_HF_LOSS" \
        DEVICE_MAP=sequential MAX_MEMORY_GIB="$MEM" \
        bash scripts/run_hp_experiment.sh || echo "  (run $run_name failed; continuing)"
    done
  done
done

echo "==== 16k LR/sched/opt sweep done ===="
