---
job_id: JOB-F1-30b-baseline
exp_id: F1
phase: 0
axis: foundation
status: pending
created: 2026-05-15
gpu_request: 3x RTX 5090 (tensor-parallel=3)
estimated_cost_gpu_hours: 3.0
job_type: eval-only
---

## Hypothesis

Unmodified `nvidia/Nemotron-3-Nano-30B-A3B-BF16` on the full 164-row `cryptarithm_guess` corpus validates the user-supplied 6.71% baseline and provides per-operator accuracy breakdown needed for Phase 1 targeted SFT.

## Setup

- Model: `nvidia/Nemotron-3-Nano-30B-A3B-BF16`
- Adapter: none
- Backend: vLLM
- Split: `_all_guess_` (164 rows)
- Prompt template: plain
- tensor-parallel: 3 (all three RTX 5090s)
- max_tokens: 7680
- temperature: 0.0
- Output: `cryptarithm_guess_plan/runs/F1_30b_baseline/eval.json`

## Command

```bash
ssh kd@192.168.1.65 "cd /home/kd/Desktop/proj/kaggle/nemotron && uv run python -m cryptag.eval \
  --split _all_guess_ \
  --model nvidia/Nemotron-3-Nano-30B-A3B-BF16 \
  --backend vllm \
  --prompt-template plain \
  --tensor-parallel 3 \
  --max-tokens 7680 \
  --temperature 0.0 \
  --out cryptarithm_guess_plan/runs/F1_30b_baseline/eval.json"
```

## Pass criterion

- `eval.json` exists.
- `overall_acc` is within 6.71% ± 2 pp (i.e., 4.71%–8.71%).
- `per_operator_acc` breakdown is present covering the 10 operator chars (`+ - * / % | & ^ < >`).
- **Escalate if** `overall_acc` < 4% or > 10% (suggests split mismatch or model issue).

## On approval

Orchestrator (main session) dispatches via tmux on home server. On completion, manifest moves to `queue/done/` with `## Result` section appended.

## Notes

- Ties up all three 5090s for ~3 hours. Coordinate with cipher_plan / cryptarithm_plan workstreams — do not run concurrently with other 5090 jobs.
- 164 rows × 7680 max_tokens = heavy; wall time is dominated by long CoT generation at temperature 0.0.
- Per-operator breakdown is the key deliverable: determines which operator sub-types to prioritize in Phase 1 SFT corpus construction.
- If overall_acc is well outside ±2 pp, check that `_all_guess_` split matches the 164 rows referenced in the spec before escalating.
