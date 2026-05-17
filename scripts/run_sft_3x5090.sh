#!/usr/bin/env bash
# SFT config for 3×RTX 5090 only (32 GB each, 96 GB total).
# Model is ~63 GB BF16 → ~21 GiB per GPU for weights, 11 GiB per GPU for activations.
# Sequential pipeline: 3 stages instead of 6 → 1/3 GPU active (33% theoretical util ceiling
# vs 16% on 6 GPUs). Fewer pipeline transitions + all-5090 bandwidth may beat 6-GPU setup.

set -euo pipefail
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,4}"  # 5090s at PCI bus 0,1,4
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
unset PYTORCH_CUDA_ALLOC_CONF 2>/dev/null || true

# ────────────────── infrastructure ──────────────────
export DEVICE_MAP="${DEVICE_MAP:-sequential}"
export MAX_MEMORY_GIB="${MAX_MEMORY_GIB:-21,21,21}"            # 63 GB / 3 = 21 GiB per GPU
export GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-none}" # 32 GB - 21 GiB weights = 11 GiB for activations
export ATTN="${ATTN:-sdpa}"
export SIMPLE_HF_LOSS="${SIMPLE_HF_LOSS:-0}"
export CPU_OFFLOAD_IN_MAX_MEMORY="${CPU_OFFLOAD_IN_MAX_MEMORY:-0}"
export BATCH_SIZE="${BATCH_SIZE:-1}"
export MICRO_BATCH="${MICRO_BATCH:-1}"

# ────────────────── HPs (same as 6-GPU baseline) ──────────────────
export LORA_R="${LORA_R:-32}"
export LORA_ALPHA="${LORA_ALPHA:-64}"
export LORA_DROPOUT="${LORA_DROPOUT:-0.0}"
export LR="${LR:-2e-4}"
export LR_SCHEDULER="${LR_SCHEDULER:-constant}"
export WARMUP_STEPS="${WARMUP_STEPS:-2}"
export WEIGHT_DECAY="${WEIGHT_DECAY:-0.0}"
export BETA1="${BETA1:-0.9}"
export BETA2="${BETA2:-0.95}"
export OPTIMIZER="${OPTIMIZER:-adamw_fp32}"

export MAX_SEQ="${MAX_SEQ:-12000}"
export NUM_STEPS="${NUM_STEPS:-999999}"
export WALL_SEC="${WALL_SEC:-3600}"

: "${RUN_NAME:=sft-3x5090-$(date +%Y%m%d-%H%M%S)}"
export RUN_NAME

exec "$(dirname "$0")/run_hp_experiment.sh"
