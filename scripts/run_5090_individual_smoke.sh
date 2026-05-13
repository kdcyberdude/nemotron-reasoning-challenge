#!/usr/bin/env bash
# Phase 2b: short LoRA SFT smoke on each RTX 5090 alone (PCI indices 0, 1, 4 on kd box).
# One visible GPU + headroom cap; same loss path as full run (--simple-hf-loss).
#
# On the server (repo root):
#   bash scripts/run_5090_individual_smoke.sh

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

: "${MAX_SEQ:=384}"
: "${NUM_STEPS:=5}"
# Physical 5090 slots (from nvidia-smi -L on kd@192.168.1.65)
for G in 0 1 4; do
  RUN="${ROOT}/runs/sft-5090-only-gpu${G}-$(date +%Y%m%d-%H%M%S)"
  mkdir -p "$RUN"
  CORPUS="${RUN}/corpus.jsonl"
  .venv/bin/python <<PY
import json
L = int("${MAX_SEQ}")
base = 9000
tokens = list(range(base, base + L))
mask = [1] * L
path = "${CORPUS}"
with open(path, "w") as f:
    for i in range(40):
        f.write(json.dumps({"problem_id": str(i), "tokens": tokens, "mask": mask}) + "\\n")
print("wrote", path)
PY
  export CUDA_VISIBLE_DEVICES="${G}"
  export CUDA_DEVICE_ORDER=PCI_BUS_ID
  export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
  unset PYTORCH_CUDA_ALLOC_CONF 2>/dev/null || true
  echo "========== 5090-only smoke on physical GPU ${G} -> visible cuda:0 =========="
  .venv/bin/python scripts/nemotron_sft_multigpu_balanced.py \
    --model-path "${ROOT}/models/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16" \
    --corpus-jsonl "$CORPUS" \
    --output-dir "${RUN}/adapter" \
    --num-steps "$NUM_STEPS" \
    --max-seq-len "$MAX_SEQ" \
    --cycle-training \
    --simple-hf-loss \
    --max-memory-gib-by-index 27 \
    --cpu-offload-in-max-memory \
    --metrics-csv "${RUN}/metrics.csv" \
    --gpu-metrics-csv "${RUN}/gpu.csv" \
    --gpu-sample-interval 3 \
    2>&1 | tee "${RUN}/train.log"
done
echo "All 5090 individual smokes finished."
