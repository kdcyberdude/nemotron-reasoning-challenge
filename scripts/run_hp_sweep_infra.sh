#!/usr/bin/env bash
# Infra sweep: gradient_checkpointing, memory layout (equal vs heterogeneous), attention.
# Pins best LoRA + LR/scheduler/optimizer from prior sweeps (env-overridable).
# Run at MAX_SEQ=8192, 30 steps each — high enough to stress activations.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

: "${BEST_R:=32}"
: "${BEST_A:=32}"
: "${BEST_LR:=2e-4}"
: "${BEST_SCHED:=cosine}"
: "${BEST_OPT:=adamw8bit}"
: "${BEST_WARMUP:=5}"

# Ordered (gc, max_memory, attn). Note Unsloth silently downgrades sdpa->eager for Nemotron_H,
# but we still record what we asked for to verify the downgrade message in train.log.
COMBOS=(
  "none|11,11,11,11,11,11|sdpa"
  "hf|11,11,11,11,11,11|sdpa"
  "none|18,18,11,11,18,11|sdpa"
  "none|22,22,18,18,22,18|sdpa"
  "none|11,11,11,11,11,11|eager"
)

i=0
for combo in "${COMBOS[@]}"; do
  IFS='|' read -r gc mem attn <<< "$combo"
  i=$((i+1))
  mem_tag=$(echo "$mem" | tr ',' '-')
  run_name=$(printf "i%02d-gc%s-mem%s-%s-r%d-a%d" "$i" "$gc" "$mem_tag" "$attn" "$BEST_R" "$BEST_A")
  echo "==== [$i/${#COMBOS[@]}] $run_name ===="
  RUN_NAME="$run_name" \
    MAX_SEQ=8192 NUM_STEPS=30 WALL_SEC=2400 \
    LORA_R="$BEST_R" LORA_ALPHA="$BEST_A" LORA_DROPOUT=0.0 \
    LR="$BEST_LR" LR_SCHEDULER="$BEST_SCHED" WARMUP_STEPS="$BEST_WARMUP" WEIGHT_DECAY=0.0 \
    BETA1=0.9 BETA2=0.95 OPTIMIZER="$BEST_OPT" \
    GRADIENT_CHECKPOINTING="$gc" ATTN="$attn" \
    DEVICE_MAP=sequential MAX_MEMORY_GIB="$mem" \
    bash scripts/run_hp_experiment.sh || echo "  (run $run_name failed; continuing)"
done

echo "==== infra sweep done ===="
