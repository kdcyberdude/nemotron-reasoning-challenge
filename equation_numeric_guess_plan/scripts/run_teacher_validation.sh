#!/usr/bin/env bash
# JOB-002 launcher: validate the (fallback) teacher on 100 stratified real puzzles.
# Single 4090:2 (24 GB). Approx wall time: 5–10 min download (first run) + 30–60 min inference.
set -euo pipefail

cd "$(dirname "$0")/../.."

export PATH="$HOME/.local/bin:$PATH"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID

OUT_DIR=equation_numeric_guess_plan/data
LOG=equation_numeric_guess_plan/runs/04_teacher_distill/exploratory
mkdir -p "$LOG"

# 1. Sample 100 puzzles (stratified, deterministic, excluding holdout_real.csv)
echo "=== Stage 1: sample 100 stratified real puzzles ==="
uv run python <<'PY'
import pandas as pd
df = pd.read_parquet('equation_numeric_guess_plan/data/train_classified.parquet')
holdout = set(pd.read_csv('equation_numeric_guess_plan/eval/holdout_real.csv')['id'])
df = df[~df['id'].isin(holdout)].copy()
ded = df[df['subtype'] == 'deduce'].sample(n=75, random_state=42)
gss = df[df['subtype'] == 'guess'].sample(n=25, random_state=42)
out = pd.concat([ded, gss])[['id', 'prompt', 'answer']]
out.to_json('equation_numeric_guess_plan/data/teacher_validation_100.jsonl', orient='records', lines=True)
print('wrote', len(out), 'puzzles')
PY

echo
echo "=== Stage 2: run teacher (DeepSeek-R1-Distill-Qwen-32B AWQ-4bit) on 4090:2 ==="
uv run python -m equation_numeric_guess_plan.eqnum.teacher \
  --puzzles equation_numeric_guess_plan/data/teacher_validation_100.jsonl \
  --out     equation_numeric_guess_plan/data/teacher_traces_validation.jsonl \
  --model   Valdemardi/DeepSeek-R1-Distill-Qwen-32B-AWQ \
  --tensor-parallel-size 1 \
  --max-model-len 3072 \
  --gpu-memory-utilization 0.92 \
  --max-num-seqs 1 \
  --chunk-size 5 \
  --temperature 0.6 \
  --max-new-tokens 2500 \
  --no-reject \
  2>&1 | tee "$LOG/teacher_validation_run.log"

echo
echo "=== JOB-002 done. Trace file: equation_numeric_guess_plan/data/teacher_traces_validation.jsonl ==="
echo "    Log: $LOG/teacher_validation_run.log"
