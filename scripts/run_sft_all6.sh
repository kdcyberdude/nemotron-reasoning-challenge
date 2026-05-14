#!/usr/bin/env bash
# Recommended SFT config for NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 on 6-GPU rig
# (3×RTX 5090 32 GB + 3×RTX 4090 24 GB).
#
# Selected from a 22-run hyperparameter sweep at MAX_SEQ=16000. Best stable result:
# k08  r=64 α=128 lr=5e-4 constant adamw_fp32 GC=hf → final loss 9.73 (step 15)
# vs runner-up k07 r=64 α=64 → 10.11, and the original baseline r=32 α=32 → 10.42.
#
# See runs/sft-hyperparam-search/FINAL_RECOMMENDATION.md for full justification,
# and runs/sft-hyperparam-search/results.md for the per-run table.
#
# Step time at MAX_SEQ=16000 with this config: ~7.5 s/step steady-state.
# Peak VRAM: 20.9 GB on the lm_head shard (cuda:5 4090).

set -euo pipefail
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
unset PYTORCH_CUDA_ALLOC_CONF 2>/dev/null || true

# ────────────────── infrastructure ──────────────────
export DEVICE_MAP="${DEVICE_MAP:-sequential}"             # balanced → MmBackward meta/cuda errors
export MAX_MEMORY_GIB="${MAX_MEMORY_GIB:-11,11,11,11,11,11}" # equal caps; spreads weights across all 6
export GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-hf}" # REQUIRED at MAX_SEQ=16000; none OOMs
export ATTN="${ATTN:-sdpa}"                              # Unsloth auto-downgrades to eager for Nemotron_H
export SIMPLE_HF_LOSS="${SIMPLE_HF_LOSS:-0}"             # CCE — REQUIRED at MAX_SEQ=16000 with lm_head LoRA
export CPU_OFFLOAD_IN_MAX_MEMORY="${CPU_OFFLOAD_IN_MAX_MEMORY:-0}"
export BATCH_SIZE="${BATCH_SIZE:-1}"
export MICRO_BATCH="${MICRO_BATCH:-1}"

# ────────────────── winning HPs from sweep ──────────────────
export LORA_R="${LORA_R:-64}"
export LORA_ALPHA="${LORA_ALPHA:-128}"     # α = 2r beats α = r at every rank tested (k01-k08)
export LORA_DROPOUT="${LORA_DROPOUT:-0.0}"
export LR="${LR:-5e-4}"                    # constant 5e-4 beats 1e-4, 2e-4 (unstable), cosine variants
export LR_SCHEDULER="${LR_SCHEDULER:-constant}"
export WARMUP_STEPS="${WARMUP_STEPS:-2}"
export WEIGHT_DECAY="${WEIGHT_DECAY:-0.0}" # bump to 0.01-0.05 for real (non-synthetic) data
export BETA1="${BETA1:-0.9}"
export BETA2="${BETA2:-0.95}"
export OPTIMIZER="${OPTIMIZER:-adamw_fp32}" # marginal win over adamw8bit; spend the VRAM for stability

export MAX_SEQ="${MAX_SEQ:-16000}"
export NUM_STEPS="${NUM_STEPS:-999999}"     # cap by wall-time on real data
export WALL_SEC="${WALL_SEC:-3600}"         # 1 hour default

: "${RUN_NAME:=sft-all6-$(date +%Y%m%d-%H%M%S)}"
export RUN_NAME

exec "$(dirname "$0")/run_hp_experiment.sh"
