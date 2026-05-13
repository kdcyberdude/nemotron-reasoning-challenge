#!/usr/bin/env bash
# Phase 2: short LoRA SFT smoke on each RTX 4090 alone (PCI indices 2, 3, 5 on kd box).
# One visible GPU + CPU offload budget so 30B bf16 can shard; keeps --simple-hf-loss + AdamW8bit.
#
# On the server (repo root):
#   bash scripts/run_4090_individual_smoke.sh

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

: "${MAX_SEQ:=384}"
: "${NUM_STEPS:=5}"
# Physical 4090 slots (from nvidia-smi -L on kd@192.168.1.65)
for G in 2 3 5; do
  RUN="${ROOT}/runs/sft-4090-only-gpu${G}-$(date +%Y%m%d-%H%M%S)"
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
  echo "========== 4090-only smoke on physical GPU ${G} -> visible cuda:0 =========="
  .venv/bin/python scripts/nemotron_sft_multigpu_balanced.py \
    --model-path "${ROOT}/models/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16" \
    --corpus-jsonl "$CORPUS" \
    --output-dir "${RUN}/adapter" \
    --num-steps "$NUM_STEPS" \
    --max-seq-len "$MAX_SEQ" \
    --cycle-training \
    --simple-hf-loss \
    --max-memory-gib-by-index 20 \
    --cpu-offload-in-max-memory \
    --metrics-csv "${RUN}/metrics.csv" \
    --gpu-metrics-csv "${RUN}/gpu.csv" \
    --gpu-sample-interval 3 \
    2>&1 | tee "${RUN}/train.log"
done
echo "All 4090 individual smokes finished."
