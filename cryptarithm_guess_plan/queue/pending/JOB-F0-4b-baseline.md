---
job_id: JOB-F0-4b-baseline
exp_id: F0
phase: 0
axis: foundation
status: pending
created: 2026-05-15
gpu_request: 1× GPU index 0 (per user: 0/1/4 free; F0 takes 0)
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
ssh kd@192.168.1.65 "cd /home/kd/Desktop/proj/kaggle/nemotron && CUDA_VISIBLE_DEVICES=0 uv run python -m cryptag.eval \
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

- Pinned to GPU 0 via `CUDA_VISIBLE_DEVICES=0`. Per user 2026-05-15: GPUs 0/1/4 free; F0 takes 0, F8-4b takes 1 → parallel.
- 4B FP8 fits comfortably on a single GPU (~2 GB).
- 23-row `guess_test` split runs in minutes; wall time dominated by model load.
- Result feeds Phase 1 SFT delta tracking and is the primary "did 4B improve?" reference.
- 30B baseline (F1) and 30B regression baseline (F8-30b) were CANCELLED per user instruction: no 30B in experimentation. 30B is reserved for the FINAL model delivery. See `queue/cancelled/` for the original manifests.
