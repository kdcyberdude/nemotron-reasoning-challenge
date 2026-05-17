---
job_id: JOB-S2-compact-cot
exp_id: S2
phase: 1
axis: axis-S (CoT format ablation)
status: pending
created: 2026-05-15
gpu_request: 1× GPU index 4
estimated_cost_gpu_hours: 3-5
job_type: training
dataset: cryptarithm_guess_plan/data/sft_S2_compact_cot.jsonl
---

## Hypothesis

Compact CoT (~45 tokens/example) delivers the same logical content as default but in compressed prose. If accuracy matches default CoT, compact style is preferred for efficiency: shorter sequences → more examples per batch, faster training, less sequence budget consumed at inference.

Expected outcome: comparable to S1 (default CoT) at lower compute cost. May under-perform if the model needs more tokens to build the procedure.

## Setup

- Model: `nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8`
- Adapter: LoRA r=32, α=32
- Dataset: `cryptarithm_guess_plan/data/sft_S2_compact_cot.jsonl` (10,000 puzzles)
- Sequence length: 8192
- Micro-batch: 4, grad-accum: 4 (effective batch 16)
- LR: 2e-4 linear decay w/ 2% warmup
- Max steps: 400
- Eval every 100 steps on `guess_val`
- Early stop: 3 consecutive evals with <0.5pp lift
- Output: `cryptarithm_guess_plan/runs/exp-s2/adapter/`
- GPU: index 4 (`CUDA_VISIBLE_DEVICES=4`)

## Command

```bash
ssh kd@192.168.1.65 "cd /home/kd/Desktop/proj/kaggle/nemotron && \
  CUDA_VISIBLE_DEVICES=4 uv run python scripts/sft_4b_single_gpu.py \
    --train-jsonl cryptarithm_guess_plan/data/sft_S2_compact_cot.jsonl \
    --val-split guess_val \
    --output-dir cryptarithm_guess_plan/runs/exp-s2/ \
    --max-steps 400 \
    --eval-every 100"
```

## Pass criterion

`cryptarithm_guess_plan/runs/exp-s2/eval_accs.json` exists. Compare `best_acc` against S0 (floor) and S1 (reference). Pass if within 2pp of S1 — then compact is a viable cheaper alternative.

## Parallelism

Can run in parallel with JOB-S0 (GPU 0) and JOB-S1 (GPU 1). All three launch together as the first parallel wave.

## On approval

Orchestrator dispatches via tmux on home server. On completion, manifest moves to `queue/done/` with `## Result` section appended.
