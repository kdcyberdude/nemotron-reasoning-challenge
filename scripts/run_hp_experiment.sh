#!/usr/bin/env bash
# Single hyperparam-search experiment.
# Writes runs/sft-hyperparam-search/<RUN_NAME>/ with config.json, train.log, metrics.csv, gpu.csv.
#
# Required:  RUN_NAME
# Optional (with sensible defaults below):
#   MAX_SEQ, NUM_STEPS, WALL_SEC, BATCH_SIZE, MICRO_BATCH,
#   LORA_R, LORA_ALPHA, LORA_DROPOUT,
#   LR, LR_SCHEDULER (constant|linear|cosine|auto), WARMUP_STEPS, WEIGHT_DECAY,
#   BETA1, BETA2, OPTIMIZER (adamw8bit|adamw_fp32),
#   GRADIENT_CHECKPOINTING (none|hf|unsloth), ATTN (sdpa|eager),
#   DEVICE_MAP, MAX_MEMORY_GIB, CUDA_VISIBLE_DEVICES, CPU_OFFLOAD_IN_MAX_MEMORY

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

: "${RUN_NAME:?RUN_NAME is required}"

: "${MAX_SEQ:=2048}"
: "${NUM_STEPS:=50}"
: "${WALL_SEC:=1800}"
: "${BATCH_SIZE:=1}"
: "${MICRO_BATCH:=1}"
: "${LORA_R:=32}"
: "${LORA_ALPHA:=32}"
: "${LORA_DROPOUT:=0.0}"
: "${LR:=2e-4}"
: "${LR_SCHEDULER:=cosine}"
: "${WARMUP_STEPS:=5}"
: "${WEIGHT_DECAY:=0.0}"
: "${BETA1:=0.9}"
: "${BETA2:=0.95}"
: "${OPTIMIZER:=adamw8bit}"
: "${GRADIENT_CHECKPOINTING:=none}"
: "${ATTN:=sdpa}"
: "${DEVICE_MAP:=sequential}"
: "${MAX_MEMORY_GIB:=11,11,11,11,11,11}"
: "${CUDA_VISIBLE_DEVICES:=0,1,2,3,4,5}"
: "${CPU_OFFLOAD_IN_MAX_MEMORY:=0}"
# 1 = use HF labels loss (materializes full logits tensor; OOMs at MAX_SEQ>=8K with full vocab on 4090).
# 0 = use Cut Cross-Entropy (avoids materializing [seq, vocab] logits; required for MAX_SEQ=16000).
: "${SIMPLE_HF_LOSS:=1}"

RUN_DIR="${ROOT}/runs/sft-hyperparam-search/${RUN_NAME}"
mkdir -p "$RUN_DIR"

cat > "$RUN_DIR/config.json" <<JSON
{
  "run_name": "${RUN_NAME}",
  "started_at": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "max_seq": ${MAX_SEQ},
  "num_steps": ${NUM_STEPS},
  "wall_sec": ${WALL_SEC},
  "batch_size": ${BATCH_SIZE},
  "micro_batch": ${MICRO_BATCH},
  "lora_r": ${LORA_R},
  "lora_alpha": ${LORA_ALPHA},
  "lora_dropout": ${LORA_DROPOUT},
  "learning_rate": ${LR},
  "lr_scheduler": "${LR_SCHEDULER}",
  "warmup_steps": ${WARMUP_STEPS},
  "weight_decay": ${WEIGHT_DECAY},
  "beta1": ${BETA1},
  "beta2": ${BETA2},
  "optimizer": "${OPTIMIZER}",
  "gradient_checkpointing": "${GRADIENT_CHECKPOINTING}",
  "attn": "${ATTN}",
  "device_map": "${DEVICE_MAP}",
  "max_memory_gib": "${MAX_MEMORY_GIB}",
  "cuda_visible_devices": "${CUDA_VISIBLE_DEVICES}",
  "cpu_offload_in_max_memory": ${CPU_OFFLOAD_IN_MAX_MEMORY},
  "simple_hf_loss": ${SIMPLE_HF_LOSS}
}
JSON

CORPUS="${RUN_DIR}/corpus.jsonl"
.venv/bin/python <<PY
import json
L = int("${MAX_SEQ}")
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
SIMPLE_FLAG=()
if [[ "${SIMPLE_HF_LOSS}" == "1" ]]; then
  SIMPLE_FLAG=(--simple-hf-loss)
fi

set +e
.venv/bin/python scripts/nemotron_sft_multigpu_balanced.py \
  --model-path "${ROOT}/models/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16" \
  --corpus-jsonl "$CORPUS" \
  --output-dir "${RUN_DIR}/adapter" \
  --num-steps "${NUM_STEPS}" \
  --max-seq-len "$MAX_SEQ" \
  --max-wall-seconds "$WALL_SEC" \
  --cycle-training \
  "${SIMPLE_FLAG[@]}" \
  --gradient-checkpointing "${GRADIENT_CHECKPOINTING}" \
  --device-map "${DEVICE_MAP}" \
  --attn "${ATTN}" \
  --batch-size "${BATCH_SIZE}" \
  --micro-batch-size "${MICRO_BATCH}" \
  --max-memory-gib-by-index "${MAX_MEMORY_GIB}" \
  --lora-r "${LORA_R}" \
  --lora-alpha "${LORA_ALPHA}" \
  --lora-dropout "${LORA_DROPOUT}" \
  --learning-rate "${LR}" \
  --lr-scheduler "${LR_SCHEDULER}" \
  --warmup-steps "${WARMUP_STEPS}" \
  --weight-decay "${WEIGHT_DECAY}" \
  --beta1 "${BETA1}" \
  --beta2 "${BETA2}" \
  --optimizer "${OPTIMIZER}" \
  "${CPU_OFFLOAD_FLAG[@]}" \
  --metrics-csv "${RUN_DIR}/metrics.csv" \
  --gpu-metrics-csv "${RUN_DIR}/gpu.csv" \
  --gpu-sample-interval 5 \
  2>&1 | tee "${RUN_DIR}/train.log"
EXIT=${PIPESTATUS[0]}
set -e

echo "exit_code=$EXIT" > "$RUN_DIR/exit_code.txt"
date -u +%Y-%m-%dT%H:%M:%SZ > "$RUN_DIR/finished_at.txt"

# Update results.md after this run
.venv/bin/python "${ROOT}/scripts/hp_summarize.py" "${ROOT}/runs/sft-hyperparam-search" || true

exit $EXIT
