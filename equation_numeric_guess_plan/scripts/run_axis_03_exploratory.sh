#!/usr/bin/env bash
# JOB-004 launcher: axis 03 synth5k_r16_e1 exploratory variant.
# Single 4090:5. SFT on 5k synth puzzles, then eval on 3 splits with vLLM+LoRA.
set -euo pipefail

cd "$(dirname "$0")/../.."

export PATH="$HOME/.local/bin:$PATH"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-5}"
# Force nvidia-smi-style GPU ordering (otherwise PyTorch's FASTEST_FIRST
# default puts 5090s before 4090s, breaking CUDA_VISIBLE_DEVICES indexing).
export CUDA_DEVICE_ORDER=PCI_BUS_ID

OUT=equation_numeric_guess_plan/runs/03_synthetic_data/synth5k_r16_e1
mkdir -p "$OUT"

echo "=== JOB-004 stage 1: prepare 5k subset ==="
head -n 5000 equation_numeric_guess_plan/data/synth_v1.jsonl > "$OUT/train_5k.jsonl"

echo "=== JOB-004 stage 2: SFT 5k puzzles, rank 16, 1 epoch ==="
uv run python -m equation_numeric_guess_plan.sft.train_eqnum_4b \
  --corpus      "$OUT/train_5k.jsonl" \
  --output-dir  "$OUT" \
  --model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 \
  --rank 16 \
  --alpha 32 \
  --max-seq 1024 \
  --epochs 1 \
  --lr 2e-4 \
  --warmup-steps 50 \
  --batch-size 4 \
  --grad-accum 2 \
  --seed 42 \
  2>&1 | tee "$OUT/train.log"

echo
echo "=== JOB-004 stage 3: eval on 3 splits (base + LoRA via vLLM) ==="
for split in holdout_real synthetic_seen_operator synthetic_unseen_operator_family; do
  uv run python -m equation_numeric_guess_plan.eqnum.eval \
    --split "equation_numeric_guess_plan/eval/${split}.csv" \
    --out   "$OUT/eval_${split}.json" \
    --exp-id "S03-${split}" \
    --model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 \
    --adapter "$OUT/adapter" \
    --backend vllm \
    --temperature 0.0 \
    --max-new-tokens 256 \
    --max-model-len 2048 \
    2>&1 | tee -a "$OUT/eval.log"
done

echo "=== JOB-004 DONE — adapter at $OUT/adapter, evals in $OUT/ ==="
