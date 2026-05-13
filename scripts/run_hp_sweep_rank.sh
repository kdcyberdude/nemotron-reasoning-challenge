#!/usr/bin/env bash
# Rank sweep: r in {8,16,32,64,128} x alpha in {r, 2r}.
# Uses BEST_LR / BEST_SCHED / BEST_OPT picked from screening (env-overridable).
# 10 runs at MAX_SEQ=2048, 30 steps each.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

: "${BEST_LR:=2e-4}"
: "${BEST_SCHED:=cosine}"
: "${BEST_OPT:=adamw8bit}"
: "${BEST_WARMUP:=5}"

RANKS=(8 16 32 64 128)
ALPHA_MULTIPLIERS=(1 2)

i=0
for r in "${RANKS[@]}"; do
  for am in "${ALPHA_MULTIPLIERS[@]}"; do
    i=$((i+1))
    a=$((r * am))
    lr_tag=$(echo "$BEST_LR" | tr '.' 'p' | tr -d '-')
    run_name=$(printf "k%02d-r%d-a%d-lr%s-%s-w%s-%s" "$i" "$r" "$a" "$lr_tag" "$BEST_SCHED" "$BEST_WARMUP" "$BEST_OPT")
    echo "==== [$i/10] $run_name ===="
    RUN_NAME="$run_name" \
      MAX_SEQ=2048 NUM_STEPS=30 WALL_SEC=900 \
      LORA_R="$r" LORA_ALPHA="$a" LORA_DROPOUT=0.0 \
      LR="$BEST_LR" LR_SCHEDULER="$BEST_SCHED" WARMUP_STEPS="$BEST_WARMUP" WEIGHT_DECAY=0.0 \
      BETA1=0.9 BETA2=0.95 OPTIMIZER="$BEST_OPT" \
      GRADIENT_CHECKPOINTING=none ATTN=sdpa \
      DEVICE_MAP=sequential MAX_MEMORY_GIB="11,11,11,11,11,11" \
      bash scripts/run_hp_experiment.sh || echo "  (run $run_name failed; continuing)"
  done
done

echo "==== rank sweep done ===="
