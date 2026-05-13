#!/usr/bin/env bash
# Two vLLM offline processes on a mixed RTX 5090 + 4090 node (homogeneous per process).
# Uses all six GPUs; BF16 / notebook-like defaults via nemotron_inference_home.py.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PATH="${HOME}/.local/bin:${PATH}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export NEMOTRON_PP=3
export NEMOTRON_TP=1
export NEMOTRON_SHARDS=2

MODEL="${NEMOTRON_MODEL_PATH:-$ROOT/models/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16}"
ADAPTER="${NEMOTRON_ADAPTER_PATH:-$ROOT/submissions/kaggle-tinker-adapter}"
DATA="${NEMOTRON_DATA_DIR:-$ROOT/dataset}"
WORK="${NEMOTRON_WORKING_DIR:-$ROOT/runs/home-inference-dual}"

run_shard() {
  local cvd="$1"
  local sid="$2"
  echo "=== shard ${sid}: CUDA_VISIBLE_DEVICES=${cvd} ==="
  CUDA_VISIBLE_DEVICES="${cvd}" uv run python nemotron_inference_home.py \
    --model "${MODEL}" \
    --adapter "${ADAPTER}" \
    --data-dir "${DATA}" \
    --working-dir "${WORK}" \
    --shard-id "${sid}" \
    --shards 2 \
    "$@"
}

# Pass-through extra args (e.g. --limit 10 --skip-cache-warmup)
if [[ "${DUAL_PARALLEL:-0}" == "1" ]]; then
  run_shard "0,1,4" 0 "$@" &
  run_shard "2,3,5" 1 "$@" &
  wait
else
  run_shard "0,1,4" 0 "$@"
  run_shard "2,3,5" 1 "$@"
fi
