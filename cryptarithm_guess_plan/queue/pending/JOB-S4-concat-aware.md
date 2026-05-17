---
job_id: JOB-S4-concat-aware
exp_id: S4
phase: 1
axis: axis-S (CoT format ablation)
status: pending
created: 2026-05-15
gpu_request: 1× GPU index 1  (after JOB-S1 completes)
estimated_cost_gpu_hours: 4-6
job_type: training
dataset: cryptarithm_guess_plan/data/sft_S4_concat_aware.jsonl
---

## Hypothesis

Concat-aware CoT (~230 tokens/example) extends default CoT with an explicit "concat sanity check" step at the end. This teaches the model to consider concatenation as a fallback when the rule is unclear — matching solver_v2's concat fallback logic.

Key motivation: on real puzzles where the rule grammar fails (~85-90% of cases per EXP-F2-DEEP), the model needs a robust fallback. Explicitly reasoning through the concat possibility may improve handling of these hard cases.

Expected outcome: may out-perform default CoT on real (OOD) `guess_val` puzzles that don't fit the standard arithmetic rule grammar.

## Setup

- Model: `nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8`
- Adapter: LoRA r=32, α=32
- Dataset: `cryptarithm_guess_plan/data/sft_S4_concat_aware.jsonl` (10,000 puzzles)
- Sequence length: 8192
- Micro-batch: 4, grad-accum: 4 (effective batch 16)
- LR: 2e-4 linear decay w/ 2% warmup
- Max steps: 400
- Eval every 100 steps on `guess_val`
- Early stop: 3 consecutive evals with <0.5pp lift
- Output: `cryptarithm_guess_plan/runs/exp-s4/adapter/`
- GPU: index 1 (second wave — after JOB-S1 finishes)

## Command

```bash
ssh kd@192.168.1.65 "cd /home/kd/Desktop/proj/kaggle/nemotron && \
  CUDA_VISIBLE_DEVICES=1 uv run python scripts/sft_4b_single_gpu.py \
    --train-jsonl cryptarithm_guess_plan/data/sft_S4_concat_aware.jsonl \
    --val-split guess_val \
    --output-dir cryptarithm_guess_plan/runs/exp-s4/ \
    --max-steps 400 \
    --eval-every 100"
```

## Pass criterion

`cryptarithm_guess_plan/runs/exp-s4/eval_accs.json` exists. Compare `best_acc` against S1 (default CoT). If S4 > S1 by ≥1pp, prefer concat-aware as the production CoT style going into Phase 2.

## Parallelism

Second wave: launches after JOB-S1 (GPU 1) completes. Can run in parallel with JOB-S3 if GPU 0 is free (after JOB-S0 completes).

## On approval

Orchestrator dispatches via tmux on home server. On completion, manifest moves to `queue/done/` with `## Result` section appended.
