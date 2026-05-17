#!/usr/bin/env bash
# D1 — minimal-supervision r=4 answer-only SFT on real hard-category training data.
#
# Why r=4: cipher_plan independently validated that r=4 answer-only SFT (no CoT)
# gives +2.5pp lift (7.58% vs 5.05%) WITHOUT output-length collapse. The model's
# reasoning prior is mostly intact at r=4; it only gets a gentle bias toward
# emitting </think> + \boxed{} earlier. RAFT (B3*) and A1 (r=32 answer-only) both
# destroyed reasoning because they distorted the model's parameters too heavily.
#
# Training data: 3869 real hard-category rows (no synthetic, no CoT traces).
# Expected outcome: boxed-commit rate climbs from ~32% toward ~50%, holding
# boxed precision near ~22% → net accuracy ~11% vs current 7%.
#
# Usage:
#   CUDA_VISIBLE_DEVICES=4 bash all_hard_categories_plan/scripts/run_d1_minimal_r4.sh
#   (or set CUDA_VISIBLE_DEVICES to any free GPU)

set -euo pipefail
cd /home/kd/Desktop/proj/kaggle/nemotron

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

CONFIG=all_hard_categories_plan/runs/D1_minimal_r4/config.yaml
EVAL_OUT=all_hard_categories_plan/runs/D1_minimal_r4
ADAPTER=$EVAL_OUT/adapter

echo "=== D1 Stage 1: SFT train (r=4 answer-only, 3869 real rows, 2 epochs) ==="
.venv/bin/python -m all_hard_categories_plan.ahc.train_sft --config "$CONFIG"

echo ""
echo "=== D1 Stage 2: eval real holdout ==="
CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES \
.venv/bin/python -m all_hard_categories_plan.ahc.eval \
    --split all_hard_categories_plan/data/splits/holdout_all.parquet \
    --backend vllm \
    --model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 \
    --adapter "$ADAPTER" \
    --output "$EVAL_OUT/eval_real.json" \
    --exp-id D1_minimal_r4_real \
    --store-per-row

echo ""
echo "=== D1 Stage 3: eval synth holdout (50/cat) ==="
CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES \
.venv/bin/python -m all_hard_categories_plan.ahc.eval \
    --split all_hard_categories_plan/data/synth/baseline_holdout.parquet \
    --backend vllm \
    --model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 \
    --adapter "$ADAPTER" \
    --output "$EVAL_OUT/eval_synth.json" \
    --exp-id D1_minimal_r4_synth \
    --store-per-row

echo ""
echo "=== D1 DONE ==="
echo "Real eval: $EVAL_OUT/eval_real.json"
python3 -c "
import json
with open('$EVAL_OUT/eval_real.json') as f: d = json.load(f)
cats = {k: round(v['accuracy']*100, 2) for k, v in d['by_category'].items()}
print(f'Overall: {round(d[\"overall\"][\"accuracy\"]*100, 2)}%')
print('Per-cat:', cats)
"
