#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/kd/Desktop/proj/kaggle/nemotron"
LOG_DIR="$ROOT/runs"
MODELS_ROOT="$ROOT/models"

source "$HOME/anaconda3/etc/profile.d/conda.sh"
conda activate vllm

mkdir -p "$LOG_DIR" "$MODELS_ROOT"

download_model() {
  local model_id="$1"
  local dir_name="$2"
  local target="$MODELS_ROOT/$dir_name"
  local log="$LOG_DIR/download-${dir_name}.log"

  {
    echo "=== $(date -Is) start $model_id -> $target ==="
    mkdir -p "$target"
    hf download "$model_id" --local-dir "$target"
    echo "=== $(date -Is) done $model_id ==="
    du -sh "$target"
    find "$target" -maxdepth 1 -type f \( -name 'config.json' -o -name '*.safetensors' -o -name 'model.safetensors.index.json' \) -print
  } 2>&1 | tee -a "$log"
}

case "${1:-}" in
  30b-bf16)
    download_model "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16" "NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"
    ;;
  4b-fp8)
    download_model "nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8" "NVIDIA-Nemotron-3-Nano-4B-FP8"
    ;;
  cascade-30b)
    download_model "nvidia/Nemotron-Cascade-2-30B-A3B" "Nemotron-Cascade-2-30B-A3B"
    ;;
  *)
    echo "usage: $0 {30b-bf16|4b-fp8|cascade-30b}" >&2
    exit 2
    ;;
esac
