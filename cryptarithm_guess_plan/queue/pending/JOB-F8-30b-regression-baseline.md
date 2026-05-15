---
job_id: JOB-F8-30b-regression-baseline
exp_id: F8
phase: 0
axis: foundation
status: pending
created: 2026-05-15
gpu_request: 3x RTX 5090 (tensor-parallel=3)
estimated_cost_gpu_hours: 2.5
job_type: eval-only
---

## Hypothesis

Running `regression_monitor` on unmodified 30B against the 400-row non-guess stratified sample captures the 30B per-category accuracy floor. This snapshot is critical for the Phase 4 transfer compatibility check — confirming the fine-tuned 4B adapter stack did not regress the 30B on non-guess categories when applied cold.

## Setup

- Model: `nvidia/Nemotron-3-Nano-30B-A3B-BF16`
- Adapter: none
- Backend: vLLM (loaded via `_load_vllm_backend` with `tensor_parallel=3`)
- Sample: `cryptarithm_guess_plan/data/regression_monitor_sample.parquet` (400 rows, stratified)
- max_tokens: 7680
- Output: `cryptarithm_guess_plan/runs/F8_regression_baseline/30b.json`

## Command

```bash
ssh kd@192.168.1.65 "cd /home/kd/Desktop/proj/kaggle/nemotron && uv run python -c \"
import json
from pathlib import Path
from cryptag.regression_monitor import run_monitor
from cryptag.eval import _load_vllm_backend
backend = _load_vllm_backend('nvidia/Nemotron-3-Nano-30B-A3B-BF16', None, 7680, tensor_parallel=3)
result = run_monitor(
    sample_path=Path('cryptarithm_guess_plan/data/regression_monitor_sample.parquet'),
    backend=backend, max_tokens=7680,
)
out = Path('cryptarithm_guess_plan/runs/F8_regression_baseline/30b.json')
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(result, indent=2))
print('Per-category acc:', result['per_category_acc'])
\""
```

## Pass criterion

- `30b.json` exists and contains a `per_category_acc` dict with entries for all categories in the 400-row sample.
- Per-category values should approximately match user-supplied baseline (e.g., `numeral` ≥ 99%, `bit_manipulation` ≈ 87.77%, `equation_numeric_deduce` ≈ 90.77%).
- **Escalate if** any high-confidence category (numeral, equation_numeric_deduce) deviates by ≥ 5 pp from user-supplied numbers (suggests split or model issue).

## On approval

Orchestrator (main session) dispatches via tmux on home server. On completion, manifest moves to `queue/done/` with `## Result` section appended.

## Notes

- Ties up all three 5090s for ~2.5 hours. Coordinate with JOB-F1-30b-baseline — do not run both simultaneously (they both request all 5090s).
- Suggested order: run F0 and F8-4b first (single-GPU, can run in parallel on different GPUs), then run F1 and F8-30b sequentially on the 5090 cluster.
- `_load_vllm_backend` signature must accept a `tensor_parallel` kwarg. Verify against `cryptag/eval.py` before dispatch; adjust kwarg name if different (e.g., `tensor_parallel_size`).
- Phase 4 use: after cold-transfer of the Phase 1/2 4B LoRA adapter to 30B, orchestrator reruns regression_monitor on the 30B+adapter and diffs `per_category_acc` against this snapshot. A drop of ≥ 5 pp on any category is a transfer-compatibility failure.
