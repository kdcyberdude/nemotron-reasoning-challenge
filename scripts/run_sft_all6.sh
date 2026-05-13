#!/usr/bin/env bash
# Phase 3: all 6 GPUs (3×5090 + 3×4090) with heterogeneous max_memory caps.
# Delegates to run_e2e_train_1h.sh with defaults for full-box training.

set -euo pipefail
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5}"
# GiB per *visible* index when PCI order is 5090,5090,4090,4090,5090,4090.
# balanced + headroom caps + optional CPU offload (defaults in run_e2e_train_1h.sh) for LoRA inject on 6 GPUs.
export DEVICE_MAP="${DEVICE_MAP:-sequential}"
# Lower equal caps force sequential to spread ~10.5GB/GPU across all 6, leaving activation headroom.
export MAX_MEMORY_GIB="${MAX_MEMORY_GIB:-11,11,11,11,11,11}"
export GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-none}"
export ATTN="${ATTN:-sdpa}"
export CPU_OFFLOAD_IN_MAX_MEMORY="${CPU_OFFLOAD_IN_MAX_MEMORY:-0}"
exec "$(dirname "$0")/run_e2e_train_1h.sh"
