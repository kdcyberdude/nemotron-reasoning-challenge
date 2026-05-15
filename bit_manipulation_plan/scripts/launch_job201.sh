#!/usr/bin/env bash
set -e
export PATH="/home/kd/.local/bin:$PATH"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=3
cd /home/kd/Desktop/proj/kaggle/nemotron
echo "=== JOB-201 v3 (OOM-fixed: max_seq=6144, paged_adamw_8bit) at $(date) ==="
echo "    CUDA_DEVICE_ORDER=$CUDA_DEVICE_ORDER  CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo ""
rm -rf bit_manipulation_plan/sft/runs/JOB-201-r32a64-3ep-huikang-targets
echo "=== Phase 1: train (huikang target_modules + save-merged + 8-bit optim + max_seq=6144) ==="
uv run python bit_manipulation_plan/sft/train_bitman_4b.py \
  --corpus bit_manipulation_plan/data/huikang_cot_corpus.jsonl \
           bit_manipulation_plan/data/synth/per_bit_corpus.jsonl \
  --output-dir bit_manipulation_plan/sft/runs/JOB-201-r32a64-3ep-huikang-targets \
  --gpu-id -1 --rank 32 --alpha 64 --epochs 3 --lr 5e-4 --max-seq 6144 \
  --batch-size 1 --grad-accum 8 --warmup-ratio 0.05 --save-merged \
  --optim paged_adamw_8bit
echo "=== Phase 2: eval on held_out_real (merged model) ==="
uv run python bit_manipulation_plan/inference/run_inference.py \
  --model bit_manipulation_plan/sft/runs/JOB-201-r32a64-3ep-huikang-targets/merged \
  --eval-set bit_manipulation_plan/eval/held_out_real.csv \
  --output bit_manipulation_plan/eval/results/JOB-201-sft-held_out.json \
  --gpu-id -1 \
  --max-num-seqs 16 --max-model-len 6144 --max-tokens 5120 \
  --gpu-memory-utilization 0.78 --no-prefix-caching
echo "=== Phase 3: eval on regression_slice ==="
uv run python bit_manipulation_plan/inference/run_inference.py \
  --model bit_manipulation_plan/sft/runs/JOB-201-r32a64-3ep-huikang-targets/merged \
  --eval-set bit_manipulation_plan/eval/regression_slice.csv \
  --output bit_manipulation_plan/eval/results/JOB-201-sft-regression.json \
  --gpu-id -1 \
  --max-num-seqs 16 --max-model-len 6144 --max-tokens 5120 \
  --gpu-memory-utilization 0.78 --no-prefix-caching
echo "=== Phase 4: eval on synthetic_eval ==="
uv run python bit_manipulation_plan/inference/run_inference.py \
  --model bit_manipulation_plan/sft/runs/JOB-201-r32a64-3ep-huikang-targets/merged \
  --eval-set bit_manipulation_plan/eval/synthetic_eval.csv \
  --output bit_manipulation_plan/eval/results/JOB-201-sft-synthetic.json \
  --gpu-id -1 \
  --max-num-seqs 16 --max-model-len 6144 --max-tokens 5120 \
  --gpu-memory-utilization 0.78 --no-prefix-caching
echo "=== JOB-201 v3 done at $(date) ==="
