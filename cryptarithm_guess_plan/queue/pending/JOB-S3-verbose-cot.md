---
job_id: JOB-S3-verbose-cot
exp_id: S3
phase: 1
axis: axis-S (CoT format ablation)
status: pending
created: 2026-05-15
gpu_request: 1× GPU index 0  (after JOB-S0 completes)
estimated_cost_gpu_hours: 4-6
job_type: training
dataset: cryptarithm_guess_plan/data/sft_S3_verbose_cot.jsonl
---

## Hypothesis

Verbose CoT (~320 tokens/example) adds explicit per-example verification in Step 4 and a dedicated "determine query operator semantics" step. If verification steps help the model build a stronger internal model of the bijection constraint, verbose style should out-perform default CoT on real (OOD) puzzles.

Expected outcome: slightly better or comparable to S1. May over-fit on synth patterns due to longer sequences if training budget is too small.

## Setup

- Model: `nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8`
- Adapter: LoRA r=32, α=32
- Dataset: `cryptarithm_guess_plan/data/sft_S3_verbose_cot.jsonl` (10,000 puzzles)
- Sequence length: 8192
- Micro-batch: 4, grad-accum: 4 (effective batch 16)
- LR: 2e-4 linear decay w/ 2% warmup
- Max steps: 400
- Eval every 100 steps on `guess_val`
- Early stop: 3 consecutive evals with <0.5pp lift
- Output: `cryptarithm_guess_plan/runs/exp-s3/adapter/`
- GPU: index 0 (second wave — after JOB-S0 finishes)

## Command

```bash
ssh kd@192.168.1.65 "cd /home/kd/Desktop/proj/kaggle/nemotron && \
  CUDA_VISIBLE_DEVICES=0 uv run python scripts/sft_4b_single_gpu.py \
    --train-jsonl cryptarithm_guess_plan/data/sft_S3_verbose_cot.jsonl \
    --val-split guess_val \
    --output-dir cryptarithm_guess_plan/runs/exp-s3/ \
    --max-steps 400 \
    --eval-every 100"
```

## Pass criterion

`cryptarithm_guess_plan/runs/exp-s3/eval_accs.json` exists. Compare `best_acc` against S1. If verbose > default, escalate to 30B in Phase 2. If verbose ≈ default, default CoT is the preferred style.

## Parallelism

Second wave: launches after JOB-S0 (GPU 0) completes. Can run in parallel with JOB-S4 if GPU 1 is free (after JOB-S1 completes).

## On approval

Orchestrator dispatches via tmux on home server. On completion, manifest moves to `queue/done/` with `## Result` section appended.
