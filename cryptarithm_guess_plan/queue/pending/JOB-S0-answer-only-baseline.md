---
job_id: JOB-S0-answer-only-baseline
exp_id: S0
phase: 1
axis: axis-S (CoT format ablation)
status: pending
created: 2026-05-15
gpu_request: 1× GPU index 0
estimated_cost_gpu_hours: 3-5
job_type: training
dataset: cryptarithm_guess_plan/data/sft_S0_answer_only.jsonl
---

## Hypothesis

Training the 4B model on answer-only completions (no CoT, just `\boxed{answer}`) establishes the SFT-no-reasoning baseline. This is the floor for axis-S: if CoT styles don't beat this, reasoning supervision isn't helping.

Expected outcome: low `guess_val` accuracy improvement — the model is learning to produce `\boxed{X}` formatting but not the solving procedure.

## Setup

- Model: `nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8`
- Adapter: LoRA r=32, α=32
- Dataset: `cryptarithm_guess_plan/data/sft_S0_answer_only.jsonl` (10,000 puzzles)
- Sequence length: 8192
- Micro-batch: 4, grad-accum: 4 (effective batch 16)
- LR: 2e-4 linear decay w/ 2% warmup
- Max steps: 400
- Eval every 100 steps on `guess_val` (real held-out split)
- Early stop: 3 consecutive evals with <0.5pp lift
- Output: `cryptarithm_guess_plan/runs/exp-s0/adapter/`
- GPU: index 0 (`CUDA_VISIBLE_DEVICES=0`)

## Command

```bash
ssh kd@192.168.1.65 "cd /home/kd/Desktop/proj/kaggle/nemotron && \
  CUDA_VISIBLE_DEVICES=0 uv run python scripts/sft_4b_single_gpu.py \
    --train-jsonl cryptarithm_guess_plan/data/sft_S0_answer_only.jsonl \
    --val-split guess_val \
    --output-dir cryptarithm_guess_plan/runs/exp-s0/ \
    --max-steps 400 \
    --eval-every 100"
```

## Pass criterion

`cryptarithm_guess_plan/runs/exp-s0/eval_accs.json` exists and contains `best_acc`. Informational baseline — no numeric threshold. The `best_acc` value feeds delta computation for S1-S4.

## Parallelism

Can run in parallel with JOB-S1-default-cot (GPU 1) and JOB-S2-compact-cot (GPU 4). S3/S4 must wait for a GPU to free up.

## On approval

Orchestrator dispatches via tmux on home server. On completion, manifest moves to `queue/done/` with `## Result` section appended.
