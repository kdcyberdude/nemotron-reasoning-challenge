#!/usr/bin/env bash
# Run a no-LoRA vLLM baseline on a cryptarithm split.
# Usage: run_baseline_vllm.sh <exp_id> <model_id_or_path> <split_parquet> <gpu_index>
set -euo pipefail

EXP_ID="${1:-B1_4b_no_lora}"
MODEL="${2:-nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16}"
SPLIT="${3:-cryptarithm_plan/data/splits/holdout_test.parquet}"
GPU="${4:-5}"

OUT_DIR="cryptarithm_plan/runs/${EXP_ID}"
mkdir -p "$OUT_DIR"

export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export CUDA_VISIBLE_DEVICES="$GPU"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

cd /home/kd/Desktop/proj/kaggle/nemotron

# Note: this depends on the crypta.eval module being importable.
# The cryptarithm_plan/tests/conftest.py trick puts cryptarithm_plan/ on sys.path
# for pytest but not for direct module invocation. So invoke as a sibling of
# cryptarithm_plan/ and let Python find it via PYTHONPATH.
export PYTHONPATH="$(pwd)/cryptarithm_plan:${PYTHONPATH:-}"

echo "=== B eval: EXP=${EXP_ID} MODEL=${MODEL} GPU=${GPU} ==="
echo "=== START: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="

.venv/bin/python -m crypta.eval \
  --split "$SPLIT" \
  --out "${OUT_DIR}/eval.json" \
  --exp-id "$EXP_ID" \
  --backend vllm \
  --model "$MODEL" \
  --max-tokens 7680 \
  --temperature 0.0

echo "=== END: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
echo
echo "==== summary ===="
.venv/bin/python -c "
import json
r = json.load(open('${OUT_DIR}/eval.json'))
print('overall_acc:', r['overall_acc'])
print('n_total:    ', r['n_total'])
print('n_correct:  ', r['n_correct'])
print('subtype_acc:', r['subtype_acc'])
print('subtype_n:  ', r['subtype_n'])
print('cot_length: ', r['cot_length_distribution'])
"
