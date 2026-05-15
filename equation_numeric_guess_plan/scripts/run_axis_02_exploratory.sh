#!/usr/bin/env bash
# JOB-003 launcher: axis 02 CoT prompt-only exploratory variant.
# Single 4090:3. Inference-only across the 3 eval splits with a CoT prefix.
set -euo pipefail

cd "$(dirname "$0")/../.."

export PATH="$HOME/.local/bin:$PATH"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-3}"
# Force PCI_BUS_ID GPU ordering (vLLM doesn't need this but consistent for any downstream PyTorch usage).
export CUDA_DEVICE_ORDER=PCI_BUS_ID

OUT=equation_numeric_guess_plan/runs/02_cot_structure/cot_prompt_only_v1
mkdir -p "$OUT"

for split in holdout_real synthetic_seen_operator synthetic_unseen_operator_family; do
  echo "=== JOB-003: eval $split (with CoT prefix) ==="
  uv run python equation_numeric_guess_plan/scripts/eval_with_cot_prefix.py \
    --split "equation_numeric_guess_plan/eval/${split}.csv" \
    --prefix-file equation_numeric_guess_plan/axes/02_cot_structure/cot_prefix_v1.txt \
    --out-json "$OUT/eval_${split}.json" \
    --exp-id "S02-${split}" \
    --model nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8 \
    --backend vllm \
    --temperature 0.0 \
    --max-new-tokens 1024 \
    --gpu-memory-utilization 0.9 \
    2>&1 | tee -a "$OUT/run.log"
  echo
done

echo "=== JOB-003 DONE — JSONs in $OUT/ ==="
