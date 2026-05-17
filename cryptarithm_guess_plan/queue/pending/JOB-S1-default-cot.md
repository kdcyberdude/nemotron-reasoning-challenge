---
job_id: JOB-S1-default-cot
exp_id: S1
phase: 1
axis: axis-S (CoT format ablation)
status: pending
created: 2026-05-15
gpu_request: 1× GPU index 1
estimated_cost_gpu_hours: 3-5
job_type: training
dataset: cryptarithm_guess_plan/data/sft_S1_default_cot.jsonl
---

## Hypothesis

Training with full default-style CoT (~190 tokens/example) teaches the model the complete solving procedure: identify operators, state transform rules, decode bijection, apply to query, encode result. This is the primary CoT format and the most likely to improve `guess_val` accuracy.

Expected outcome: measurable improvement over S0 (answer-only). Default CoT is the reference style for all other comparisons.

## Setup

- Model: `nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8`
- Adapter: LoRA r=32, α=32
- Dataset: `cryptarithm_guess_plan/data/sft_S1_default_cot.jsonl` (10,000 puzzles)
- Sequence length: 8192
- Micro-batch: 4, grad-accum: 4 (effective batch 16)
- LR: 2e-4 linear decay w/ 2% warmup
- Max steps: 400
- Eval every 100 steps on `guess_val`
- Early stop: 3 consecutive evals with <0.5pp lift
- Output: `cryptarithm_guess_plan/runs/exp-s1/adapter/`
- GPU: index 1 (`CUDA_VISIBLE_DEVICES=1`)

## Command

```bash
ssh kd@192.168.1.65 "cd /home/kd/Desktop/proj/kaggle/nemotron && \
  CUDA_VISIBLE_DEVICES=1 uv run python scripts/sft_4b_single_gpu.py \
    --train-jsonl cryptarithm_guess_plan/data/sft_S1_default_cot.jsonl \
    --val-split guess_val \
    --output-dir cryptarithm_guess_plan/runs/exp-s1/ \
    --max-steps 400 \
    --eval-every 100"
```

## Pass criterion

`cryptarithm_guess_plan/runs/exp-s1/eval_accs.json` exists and `best_acc > S0_best_acc`. Quantified improvement over answer-only baseline required to pass.

## Parallelism

Can run in parallel with JOB-S0 (GPU 0) and JOB-S2 (GPU 4). S3/S4 queue after.

## On approval

Orchestrator dispatches via tmux on home server. On completion, manifest moves to `queue/done/` with `## Result` section appended.
