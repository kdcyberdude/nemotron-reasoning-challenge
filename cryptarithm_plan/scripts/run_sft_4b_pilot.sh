#!/usr/bin/env bash
# Run the 4B Nemotron LoRA SFT pilot on the home server.
# Usage: run_sft_4b_pilot.sh <exp_id> <gpu_index> [extra args passed to sft_train]
#
# Example:
#   bash cryptarithm_plan/scripts/run_sft_4b_pilot.sh S01_huikang_verified 5
#
# Defaults (overridable via env):
#   MODEL=nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
#   RANK=32  ALPHA=64  EPOCHS=3  LR=2e-4
#   PER_DEVICE_BATCH=1  GRAD_ACCUM=16   # effective bs=16
#   MAX_SEQ=4096
set -euo pipefail

EXP_ID="${1:?exp_id required}"
GPU_INDEX="${2:?gpu_index required}"
shift 2 || true

MODEL="${MODEL:-nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16}"
SFT_JSONL="${SFT_JSONL:-cryptarithm_plan/data/sft/huikang_verified_train.jsonl}"
OUT_DIR="cryptarithm_plan/runs/${EXP_ID}"
RANK="${RANK:-32}"
ALPHA="${ALPHA:-64}"
EPOCHS="${EPOCHS:-3}"
LR="${LR:-2e-4}"
PER_DEVICE_BATCH="${PER_DEVICE_BATCH:-1}"
GRAD_ACCUM="${GRAD_ACCUM:-16}"
MAX_SEQ="${MAX_SEQ:-4096}"

mkdir -p "$OUT_DIR"

export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export CUDA_VISIBLE_DEVICES="$GPU_INDEX"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$(pwd)/cryptarithm_plan${PYTHONPATH:+:$PYTHONPATH}"
BOXED_SMOKE_STEP="${BOXED_SMOKE_STEP:-50}"

echo "==== SFT pilot config ===="
echo "  exp_id:           $EXP_ID"
echo "  CUDA_VISIBLE_DEV: $GPU_INDEX"
echo "  model:            $MODEL"
echo "  sft_jsonl:        $SFT_JSONL"
echo "  out_dir:          $OUT_DIR"
echo "  rank:             $RANK"
echo "  alpha:            $ALPHA"
echo "  epochs:           $EPOCHS"
echo "  lr:               $LR"
echo "  effective_batch:  $((PER_DEVICE_BATCH * GRAD_ACCUM))"
echo "  max_seq:          $MAX_SEQ"
echo "================================"

.venv/bin/python -m crypta.sft_train \
  --model "$MODEL" \
  --sft-jsonl "$SFT_JSONL" \
  --out "$OUT_DIR" \
  --rank "$RANK" \
  --alpha "$ALPHA" \
  --epochs "$EPOCHS" \
  --lr "$LR" \
  --per-device-batch-size "$PER_DEVICE_BATCH" \
  --grad-accum "$GRAD_ACCUM" \
  --max-seq "$MAX_SEQ" \
  --boxed-smoke-step "$BOXED_SMOKE_STEP" \
  "$@" 2>&1 | tee "${OUT_DIR}/train.log"

echo
echo "==== eval the freshly-trained adapter on holdout_test (vLLM) ===="
ADAPTER="${OUT_DIR}/adapter_final"
bash cryptarithm_plan/scripts/run_baseline_vllm.sh \
  "${EXP_ID}_eval" \
  "$MODEL" \
  "cryptarithm_plan/data/splits/holdout_test.parquet" \
  "$GPU_INDEX" \
  --adapter "$ADAPTER"
