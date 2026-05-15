---
job_id: JOB-F0-4b-baseline
exp_id: F0
phase: 0
axis: foundation
status: pending
created: 2026-05-15
gpu_request: 1x any GPU (4B FP8 ~2 GB, fits 4090 or 5090)
estimated_cost_gpu_hours: 0.3
job_type: eval-only
---

## Hypothesis

Unmodified `nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8` on `guess_test` (23 rows) establishes the 4B accuracy floor on `cryptarithm_guess` before any SFT intervention.

## Setup

- Model: `nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8`
- Adapter: none
- Backend: vLLM
- Split: `guess_test` (23 rows, `data/splits/guess_splits.json`)
- Prompt template: plain
- max_tokens: 7680
- temperature: 0.0
- Output: `cryptarithm_guess_plan/runs/F0_4b_baseline/eval.json`

## Command

```bash
ssh kd@192.168.1.65 "cd /home/kd/Desktop/proj/kaggle/nemotron && uv run python -m cryptag.eval \
  --split guess_test \
  --model nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8 \
  --backend vllm \
  --prompt-template plain \
  --max-tokens 7680 \
  --temperature 0.0 \
  --out cryptarithm_guess_plan/runs/F0_4b_baseline/eval.json"
```

## Pass criterion

`eval.json` exists and contains `overall_acc`. No numeric threshold — informational baseline only.

## On approval

Orchestrator (main session) dispatches via tmux on home server. On completion, manifest moves to `queue/done/` with `## Result` section appended.

## Notes

- 4B FP8 fits comfortably on any available GPU (even a single 4090). Pick whichever is idle.
- 23-row `guess_test` split runs in minutes; wall time dominated by model load.
- Result feeds Phase 1 SFT delta tracking and is the primary "did 4B improve?" reference.
