#!/usr/bin/env bash
# Validate top-N candidate configs at full MAX_SEQ=16000 with longer training.
# Each run gets WALL_SEC=2400 (40 min) and NUM_STEPS=100 (whichever comes first).
#
# Pass candidate configs as CSV file: scripts/_long_candidates.csv with columns:
#   name,r,a,lr,sched,warm,opt,gc,attn,mem
# (header line ignored).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CANDIDATES="${1:-${ROOT}/scripts/_long_candidates.csv}"
[ -f "$CANDIDATES" ] || { echo "Missing candidates file: $CANDIDATES"; exit 1; }

i=0
tail -n +2 "$CANDIDATES" | while IFS=, read -r name r a lr sched warm opt gc attn mem; do
  [ -z "$name" ] && continue
  i=$((i+1))
  run_name="long-${name}"
  echo "==== [$i] $run_name ===="
  RUN_NAME="$run_name" \
    MAX_SEQ=16000 NUM_STEPS=100 WALL_SEC=2400 \
    LORA_R="$r" LORA_ALPHA="$a" LORA_DROPOUT=0.0 \
    LR="$lr" LR_SCHEDULER="$sched" WARMUP_STEPS="$warm" WEIGHT_DECAY=0.0 \
    BETA1=0.9 BETA2=0.95 OPTIMIZER="$opt" \
    GRADIENT_CHECKPOINTING="$gc" ATTN="$attn" \
    DEVICE_MAP=sequential MAX_MEMORY_GIB="$mem" \
    bash scripts/run_hp_experiment.sh || echo "  (run $run_name failed; continuing)"
done

echo "==== validation done ===="
