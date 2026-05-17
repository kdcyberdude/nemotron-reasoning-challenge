#!/usr/bin/env bash
# JOB-008 launcher: Axis 03 deepening — 20k synth SFT.
# Same config as JOB-004 (run_axis_03_exploratory.sh) but with 20k rows.
set -euo pipefail

cd "$(dirname "$0")/../.."

export PATH="$HOME/.local/bin:$PATH"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID

OUT=equation_numeric_guess_plan/runs/03_synthetic_data/synth20k_r16_e1
mkdir -p "$OUT"

echo "=== JOB-008 stage 1: prepare 20k subset ==="
head -n 20000 equation_numeric_guess_plan/data/synth_v1.jsonl > "$OUT/train_20k.jsonl"

echo "=== JOB-008 stage 2: SFT 20k puzzles ==="
uv run python -m equation_numeric_guess_plan.sft.train_eqnum_4b \
  --corpus      "$OUT/train_20k.jsonl" \
  --output-dir  "$OUT" \
  --model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 \
  --rank 16 \
  --alpha 32 \
  --max-seq 1024 \
  --epochs 1 \
  --lr 2e-4 \
  --warmup-steps 100 \
  --batch-size 4 \
  --grad-accum 2 \
  --seed 42 \
  2>&1 | tee "$OUT/train.log"

echo
echo "=== JOB-008 stage 3: eval on 3 splits ==="
for split in holdout_real synthetic_seen_operator synthetic_unseen_operator_family; do
  uv run python -m equation_numeric_guess_plan.eqnum.eval \
    --split "equation_numeric_guess_plan/eval/${split}.csv" \
    --out   "$OUT/eval_${split}.json" \
    --exp-id "S03-20k-${split}" \
    --model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 \
    --adapter "$OUT/adapter" \
    --backend vllm \
    --temperature 0.0 \
    --max-new-tokens 256 \
    --max-model-len 2048 \
    --chat-template \
    2>&1 | tee -a "$OUT/eval.log"
done

echo "=== JOB-008 DONE — adapter + evals in $OUT/ ==="
