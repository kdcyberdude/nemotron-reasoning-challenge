#!/usr/bin/env bash
# Recommended SFT config for NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 on 6-GPU rig
# (3×RTX 5090 32 GB + 3×RTX 4090 24 GB).
#
# HP sweep winner: r=32 α=64 lr=2e-4 constant adamw_fp32 GC=none MAX_SEQ=12000
# Throughput: ~9.3 s/step at bs=2, peak 24.12 GB (o07 smoke test).
# GPU reorder (CUDA_VISIBLE_DEVICES=2,3,5,0,1,4) puts lm_head shard on a 5090.
# Heterogeneous caps (4090s=10GiB, 5090s=13GiB) spread weights evenly across all 6.
#
# See runs/sft-hyperparam-search/FINAL_RECOMMENDATION.md for full sweep details.

set -euo pipefail
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2,3,5,0,1,4}"  # lm_head → 5090
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
unset PYTORCH_CUDA_ALLOC_CONF 2>/dev/null || true

# ────────────────── infrastructure ──────────────────
export DEVICE_MAP="${DEVICE_MAP:-sequential}"
export MAX_MEMORY_GIB="${MAX_MEMORY_GIB:-10,10,10,13,13,13}"  # 4090s=10GiB, 5090s=13GiB
export GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-none}" # fits at MAX_SEQ=12000; use hf if OOM
export ATTN="${ATTN:-sdpa}"                                     # FA2 gives no benefit (Mamba-bound)
export SIMPLE_HF_LOSS="${SIMPLE_HF_LOSS:-0}"                    # CCE required — avoids [seq,vocab] materialization
export CPU_OFFLOAD_IN_MAX_MEMORY="${CPU_OFFLOAD_IN_MAX_MEMORY:-0}"
export BATCH_SIZE="${BATCH_SIZE:-2}"
export MICRO_BATCH="${MICRO_BATCH:-2}"

# ────────────────── HPs ──────────────────
export LORA_R="${LORA_R:-32}"
export LORA_ALPHA="${LORA_ALPHA:-64}"      # α=2r beats α=r at every rank tested
export LORA_DROPOUT="${LORA_DROPOUT:-0.0}"
export LR="${LR:-2e-4}"
export LR_SCHEDULER="${LR_SCHEDULER:-constant}"
export WARMUP_STEPS="${WARMUP_STEPS:-2}"
export WEIGHT_DECAY="${WEIGHT_DECAY:-0.0}" # bump to 0.01-0.05 on real data
export BETA1="${BETA1:-0.9}"
export BETA2="${BETA2:-0.95}"
export OPTIMIZER="${OPTIMIZER:-adamw_fp32}"

export MAX_SEQ="${MAX_SEQ:-12000}"
export NUM_STEPS="${NUM_STEPS:-999999}"     # cap by wall-time on real data
export WALL_SEC="${WALL_SEC:-3600}"         # 1 hour default

: "${RUN_NAME:=sft-all6-$(date +%Y%m%d-%H%M%S)}"
export RUN_NAME

exec "$(dirname "$0")/run_hp_experiment.sh"
