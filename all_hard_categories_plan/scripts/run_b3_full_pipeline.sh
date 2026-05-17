#!/usr/bin/env bash
# Pipeline: filter RAFT samples → profile → update config → train
# Run on rig after full RAFT sampling completes.
# Usage: bash all_hard_categories_plan/scripts/run_b3_full_pipeline.sh

set -e
cd /home/kd/Desktop/proj/kaggle/nemotron

SAMPLES=all_hard_categories_plan/runs/raft_full/samples.jsonl
TRAIN_PARQUET=all_hard_categories_plan/runs/B3_raft_full/train.parquet
CONFIG=all_hard_categories_plan/runs/B3_raft_full/config.yaml
OUTPUT_DIR=all_hard_categories_plan/runs/B3_raft_full

echo "=== Step 1: filter_positives ==="
.venv/bin/python -m all_hard_categories_plan.ahc.filter_positives \
    --input "$SAMPLES" \
    --output "$TRAIN_PARQUET" \
    --keep-top-k-per-prompt 1

echo ""
echo "=== Step 2: profile_corpus ==="
PROFILE_OUT=$(.venv/bin/python -m all_hard_categories_plan.ahc.profile_corpus \
    --data "$TRAIN_PARQUET" \
    --model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 2>&1 | tee /dev/stderr | \
    grep "RECOMMENDED max_seq" | grep -oP '\d+$')

echo ""
echo "Recommended max_seq from p99: $PROFILE_OUT"

# Update config.yaml with actual max_seq
sed -i "s/max_seq_length: PLACEHOLDER/max_seq_length: $PROFILE_OUT/" "$CONFIG"
echo "Updated $CONFIG with max_seq_length: $PROFILE_OUT"

echo ""
echo "=== Step 3: training on GPU 4 (5090, 32GB) ==="
LOG=/tmp/ahc-b3-full-train.log
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=4

nohup bash -c "CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 \
    .venv/bin/python -m all_hard_categories_plan.ahc.train_sft \
    --config $CONFIG" \
    > "$LOG" 2>&1 &

TRAIN_PID=$!
echo "Training launched: pid=$TRAIN_PID, log=$LOG"
echo "Monitor: tail -f $LOG"
echo ""
echo "Done. Training running in background (pid=$TRAIN_PID)."
