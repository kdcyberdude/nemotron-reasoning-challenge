#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_ID="${MODEL_ID:-nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16}"
MODEL_DIR="${MODEL_DIR:-$ROOT/models/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16}"

source "$HOME/anaconda3/etc/profile.d/conda.sh"
conda activate vllm

mkdir -p "$MODEL_DIR"
hf download "$MODEL_ID" --local-dir "$MODEL_DIR"
