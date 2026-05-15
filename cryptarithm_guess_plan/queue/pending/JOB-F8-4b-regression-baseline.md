---
job_id: JOB-F8-4b-regression-baseline
exp_id: F8
phase: 0
axis: foundation
status: pending
created: 2026-05-15
gpu_request: 1× GPU index 1 (per user: 0/1/4 free; F0 takes 0, F8-4b takes 1 → parallel)
estimated_cost_gpu_hours: 0.5
job_type: eval-only
---

## Hypothesis

Running `regression_monitor` on unmodified 4B against the 400-row non-guess stratified sample captures the per-category accuracy floor before any SFT. This snapshot is the reference point for forgetting checks throughout Phase 1+.

## Setup

- Model: `nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8`
- Adapter: none
- Backend: vLLM (loaded via `_load_vllm_backend`)
- Sample: `cryptarithm_guess_plan/data/regression_monitor_sample.parquet` (400 rows, stratified)
- max_tokens: 7680
- Output: `cryptarithm_guess_plan/runs/F8_regression_baseline/4b.json`

## Command

```bash
ssh kd@192.168.1.65 "cd /home/kd/Desktop/proj/kaggle/nemotron && CUDA_VISIBLE_DEVICES=1 uv run python -c \"
import json
from pathlib import Path
from cryptag.regression_monitor import run_monitor
from cryptag.eval import _load_vllm_backend
backend = _load_vllm_backend('nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8', None, 7680)
result = run_monitor(
    sample_path=Path('cryptarithm_guess_plan/data/regression_monitor_sample.parquet'),
    backend=backend, max_tokens=7680,
)
out = Path('cryptarithm_guess_plan/runs/F8_regression_baseline/4b.json')
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(result, indent=2))
print('Per-category acc:', result['per_category_acc'])
\""
```

## Pass criterion

`4b.json` exists and contains a `per_category_acc` dict with entries for all categories in the 400-row sample. No numeric threshold — informational baseline only.

## On approval

Orchestrator (main session) dispatches via tmux on home server. On completion, manifest moves to `queue/done/` with `## Result` section appended.

## Notes

- Pinned to GPU 1 via `CUDA_VISIBLE_DEVICES=1`. Per user 2026-05-15: GPUs 0/1/4 are free; F0 takes 0, F8-4b takes 1 → runs in parallel with F0.
- 400 rows × 7680 max_tokens is ~0.5 GPU-hours; wall time varies by GPU speed.
- Output JSON is consumed by the Phase 1+ forgetting check: after any 4B SFT, orchestrator reruns regression_monitor and diffs `per_category_acc` against this snapshot. A drop of ≥ 5 pp on any category triggers a rollback gate.
- `_load_vllm_backend` signature must accept `(model_id, adapter_path, max_tokens)` with `adapter_path=None` for base model. Verify against `cryptag/eval.py` if the command errors on import.
