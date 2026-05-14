#!/usr/bin/env bash
# Rank sweep at MAX_SEQ=16000 with CCE: r in {8,16,32,64,128} x alpha in {r, 2r}.
# Uses BEST_LR / BEST_SCHED / BEST_OPT / BEST_WARMUP picked from screening
# (env-overridable). 10 runs, 15 steps each at MAX_SEQ=16000.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

: "${BEST_LR:=2e-4}"
: "${BEST_SCHED:=cosine}"
: "${BEST_OPT:=adamw8bit}"
: "${BEST_WARMUP:=2}"
: "${NUM_STEPS:=15}"
: "${WALL_SEC:=900}"
: "${MAX_SEQ:=16000}"
: "${MEM:=11,11,11,11,11,11}"
: "${GC:=hf}"

RANKS=(8 16 32 64 128)
ALPHA_MULTIPLIERS=(1 2)

i=0
for r in "${RANKS[@]}"; do
  for am in "${ALPHA_MULTIPLIERS[@]}"; do
    i=$((i+1))
    a=$((r * am))
    lr_tag=$(echo "$BEST_LR" | tr '.' 'p' | tr -d '-')
    run_name=$(printf "k%02d-16k-r%d-a%d-lr%s-%s-w%s-%s" "$i" "$r" "$a" "$lr_tag" "$BEST_SCHED" "$BEST_WARMUP" "$BEST_OPT")
    echo "==== [$i/10] $run_name ===="
    RUN_NAME="$run_name" \
      MAX_SEQ="$MAX_SEQ" NUM_STEPS="$NUM_STEPS" WALL_SEC="$WALL_SEC" \
      LORA_R="$r" LORA_ALPHA="$a" LORA_DROPOUT=0.0 \
      LR="$BEST_LR" LR_SCHEDULER="$BEST_SCHED" WARMUP_STEPS="$BEST_WARMUP" WEIGHT_DECAY=0.0 \
      BETA1=0.9 BETA2=0.95 OPTIMIZER="$BEST_OPT" \
      GRADIENT_CHECKPOINTING="$GC" ATTN=sdpa SIMPLE_HF_LOSS=0 \
      DEVICE_MAP=sequential MAX_MEMORY_GIB="$MEM" \
      bash scripts/run_hp_experiment.sh || echo "  (run $run_name failed; continuing)"
  done
done

echo "==== rank sweep done ===="
