#!/usr/bin/env bash
# Sweep at MAX_SEQ=8192, lm_head EXCLUDED from LoRA targets (necessary because
# HF loss path's [seq, vocab] logits + .float() upcast + log_softmax peak
# exceeds 24 GB on GPU 5 (4090) with lm_head LoRA active).
# Other LoRA targets (q/k/v/o/up/down/in/out_proj) remain in.
#
# Phase A: LR x scheduler at fixed r=32, alpha=32, adamw8bit (6 runs)
# Phase B: optimizer at best LR/sched (1 run; adamw_fp32 vs adamw8bit)
# Phase C: rank sweep at best LR/sched/opt (3 runs; r in {16, 64, 128})
# Phase D: alpha=2r at best r (1 run)
# Phase E: GC=none vs GC=hf at best config (1 run; will OOM if peak too high)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

: "${NUM_STEPS:=25}"
: "${WALL_SEC:=1200}"
COMMON_OPTS=(
  "MAX_SEQ=8192" "NUM_STEPS=$NUM_STEPS" "WALL_SEC=$WALL_SEC"
  "LORA_DROPOUT=0.0"
  "WARMUP_STEPS=3" "WEIGHT_DECAY=0.0"
  "BETA1=0.9" "BETA2=0.95"
  "GRADIENT_CHECKPOINTING=hf"
  "ATTN=sdpa" "SIMPLE_HF_LOSS=1"
  "DEVICE_MAP=sequential" "MAX_MEMORY_GIB=11,11,11,11,11,11"
  "NEMOTRON_TARGET_MODULES=q_proj,k_proj,v_proj,o_proj,up_proj,down_proj,in_proj,out_proj"
)

run() {
  local name="$1"; shift
  echo "==== $name ===="
  env RUN_NAME="$name" "${COMMON_OPTS[@]}" "$@" bash scripts/run_hp_experiment.sh \
    || echo "  (run $name failed; continuing)"
}

# Phase A: LR (3) x scheduler (2) at r=32, alpha=32, adamw8bit
i=0
for lr in 1e-4 2e-4 5e-4; do
  for sched in constant cosine; do
    i=$((i+1))
    lr_tag=$(echo "$lr" | tr '.' 'p' | tr -d '-')
    run "a$(printf '%02d' $i)-8k-r32-a32-lr${lr_tag}-${sched}-w3-adamw8bit" \
      LORA_R=32 LORA_ALPHA=32 LR="$lr" LR_SCHEDULER="$sched" OPTIMIZER=adamw8bit
  done
done

# Phase B: fp32 optimizer at canonical settings
run "b01-8k-r32-a32-lr2e4-cosine-w3-adamw_fp32" \
  LORA_R=32 LORA_ALPHA=32 LR=2e-4 LR_SCHEDULER=cosine OPTIMIZER=adamw_fp32

# Phase C: rank sweep at best LR=2e-4 cosine adamw8bit
for r in 16 64 128; do
  run "c-8k-r${r}-a${r}-lr2e4-cosine-w3-adamw8bit" \
    LORA_R="$r" LORA_ALPHA="$r" LR=2e-4 LR_SCHEDULER=cosine OPTIMIZER=adamw8bit
done

# Phase D: alpha=2r at the most promising r (32) — common best-practice
run "d01-8k-r32-a64-lr2e4-cosine-w3-adamw8bit" \
  LORA_R=32 LORA_ALPHA=64 LR=2e-4 LR_SCHEDULER=cosine OPTIMIZER=adamw8bit

echo "==== 8k sweep done ===="
