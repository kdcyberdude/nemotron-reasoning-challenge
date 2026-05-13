#!/usr/bin/env bash
# One-hour monitored Nemotron LoRA SFT on kd@192.168.1.65 (or run locally).
# Uses HF native loss + AdamW8bit (see script header) until CCE + fp32 Adam is stable on 6 GPUs.
#
# Defaults target **all six GPUs**: DEVICE_MAP=sequential, ATTN=sdpa,
# MAX_MEMORY_GIB=11,11,11,11,11,11 (equal low caps force all 6 GPUs; activation headroom 13-21GB each),
# GRADIENT_CHECKPOINTING=none (avoids Mamba+meta backward errors).
# CPU_OFFLOAD_IN_MAX_MEMORY=0 by default — PEFT + CPU-sharded weights caused Mamba backward meta/cuda errors.
#
# Usage (on GPU server, repo root):
#   bash scripts/run_e2e_train_1h.sh
#
# Phase 3 — all 6 GPUs (default): set CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 and heterogeneous caps.
# Phase 2 — each 4090 alone: bash scripts/run_4090_individual_smoke.sh
#
# Usage (on GPU server, repo root):
#   bash scripts/run_e2e_train_1h.sh
#   # or:
#   bash scripts/run_sft_all6.sh
#
# Override:
#   DEVICE_MAP=balanced MAX_SEQ=1024 MAX_MEMORY_GIB=30,30,22,22,30,22 ATTN=sdpa GRADIENT_CHECKPOINTING=hf bash scripts/run_e2e_train_1h.sh

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

: "${MAX_SEQ:=512}"
: "${CUDA_VISIBLE_DEVICES:=0,1,2,3,4,5}"
: "${WALL_SEC:=3600}"
: "${DEVICE_MAP:=sequential}"
# 5090,5090,4090,4090,5090,4090 — headroom for bf16 + fp32 LoRA; keep weights on GPUs (see cpu offload below).
: "${MAX_MEMORY_GIB:=11,11,11,11,11,11}"
# none: no activation checkpointing — often required for 6×GPU MoE + device_map + Mamba backward.
: "${GRADIENT_CHECKPOINTING:=none}"
: "${ATTN:=sdpa}"
: "${BATCH_SIZE:=1}"
: "${MICRO_BATCH:=1}"
# Set to 1 only if you must spill weights to RAM; default 0 — CPU offload breaks backward with this stack.
: "${CPU_OFFLOAD_IN_MAX_MEMORY:=0}"
RUN_DIR="${ROOT}/runs/e2e-train-1h-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RUN_DIR"

CORPUS="${RUN_DIR}/corpus.jsonl"
MAX_SEQ_INT="${MAX_SEQ}"
.venv/bin/python <<PY
import json
L = int("${MAX_SEQ_INT}")
base = 8000
tokens = list(range(base, base + L))
mask = [1] * L
path = "${CORPUS}"
with open(path, "w") as f:
    for i in range(200):
        f.write(json.dumps({"problem_id": str(i), "tokens": tokens, "mask": mask}) + "\\n")
print("wrote", path, "L=", L)
PY

export CUDA_VISIBLE_DEVICES
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
unset PYTORCH_CUDA_ALLOC_CONF 2>/dev/null || true

CPU_OFFLOAD_FLAG=()
if [[ "${CPU_OFFLOAD_IN_MAX_MEMORY}" == "1" ]]; then
  CPU_OFFLOAD_FLAG=(--cpu-offload-in-max-memory)
fi

exec .venv/bin/python scripts/nemotron_sft_multigpu_balanced.py \
  --model-path "${ROOT}/models/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16" \
  --corpus-jsonl "$CORPUS" \
  --output-dir "${RUN_DIR}/adapter" \
  --num-steps 999999 \
  --max-seq-len "$MAX_SEQ" \
  --max-wall-seconds "$WALL_SEC" \
  --cycle-training \
  --simple-hf-loss \
  --gradient-checkpointing "${GRADIENT_CHECKPOINTING}" \
  --device-map "${DEVICE_MAP}" \
  --attn "${ATTN}" \
  --batch-size "${BATCH_SIZE}" \
  --micro-batch-size "${MICRO_BATCH}" \
  --max-memory-gib-by-index "${MAX_MEMORY_GIB}" \
  "${CPU_OFFLOAD_FLAG[@]}" \
  --metrics-csv "${RUN_DIR}/metrics.csv" \
  --gpu-metrics-csv "${RUN_DIR}/gpu.csv" \
  --gpu-sample-interval 5 \
  2>&1 | tee "${RUN_DIR}/train.log"
