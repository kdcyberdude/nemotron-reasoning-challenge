#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/kd/Desktop/proj/kaggle/nemotron"
SESSION="${SESSION:-nemotron-train-bench}"
MODEL_DIR="${MODEL_DIR:-$ROOT/models/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16}"
ADAPTER_DIR="${ADAPTER_DIR:-$ROOT/submissions/first-smoke-test/adapter}"
TRAIN_CSV="${TRAIN_CSV:-$ROOT/dataset/train.csv}"
OUT_DIR="${OUT_DIR:-$ROOT/runs/train-bench-lora-bf16}"
TP="${TP:-2}"
GPUS="${GPUS:-0,1}"
LIMIT="${LIMIT:-20}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.78}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"

source "$HOME/anaconda3/etc/profile.d/conda.sh"
conda activate vllm

mkdir -p "$OUT_DIR"

RUN_CMD="source \"$HOME/anaconda3/etc/profile.d/conda.sh\" && conda activate vllm && cd \"$ROOT\" && export CUDA_DEVICE_ORDER=PCI_BUS_ID && export CUDA_VISIBLE_DEVICES=\"$GPUS\" && python \"$ROOT/scripts/train_benchmark_vllm.py\" --model \"$MODEL_DIR\" --adapter \"$ADAPTER_DIR\" --train-csv \"$TRAIN_CSV\" --output-dir \"$OUT_DIR\" --tensor-parallel-size \"$TP\" --gpu-memory-utilization \"$GPU_MEM_UTIL\" --max-model-len \"$MAX_MODEL_LEN\" --resume --limit \"$LIMIT\" 2>&1 | tee \"$OUT_DIR/run.log\""

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session $SESSION already exists"
  exit 1
fi

tmux new-session -d -s "$SESSION" "$RUN_CMD"
