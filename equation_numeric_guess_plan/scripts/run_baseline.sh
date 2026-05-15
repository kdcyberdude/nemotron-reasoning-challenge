#!/usr/bin/env bash
# Phase 2 baseline launcher: 4B Nemotron no-LoRA across the three eval splits.
# Run from the repo root: /Users/kd/Desktop/proj/kaggle/nemotron
set -euo pipefail

cd "$(dirname "$0")/../.."

OUT_DIR=equation_numeric_guess_plan/runs/00_baseline/exploratory
mkdir -p "$OUT_DIR"

# Ensure uv is on PATH when invoked over non-interactive SSH on the home rig.
export PATH="$HOME/.local/bin:$PATH"

# Restrict to the one currently-free 24 GB 4090 at index 2 (5090s saturated).
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
# Force nvidia-smi-style GPU ordering for any PyTorch consumers.
export CUDA_DEVICE_ORDER=PCI_BUS_ID

MODEL="${EQNUM_BASELINE_MODEL:-nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8}"

for split in holdout_real synthetic_seen_operator synthetic_unseen_operator_family; do
  out="${OUT_DIR}/eval_${split}.json"
  echo "=== Running baseline on $split (out=$out) ==="
  uv run python -m equation_numeric_guess_plan.eqnum.eval \
    --split "equation_numeric_guess_plan/eval/${split}.csv" \
    --out "$out" \
    --exp-id "B0-${split}" \
    --backend vllm \
    --model "$MODEL" \
    --temperature 0.0 \
    --max-new-tokens 1024 \
    --tensor-parallel-size 1
  echo "wrote $out"
  echo
done

echo "=== Baseline done. JSONs in $OUT_DIR/ ==="
