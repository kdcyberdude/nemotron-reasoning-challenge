---
id: JOB-AHC-001
axis: F6_baseline
variant: 4b_no_lora_real_plus_synth
hypothesis: "Establishes the 4B no-LoRA baseline on the combined real holdout (864 rows: 200 cipher + 200 bit_manipulation + 197 cryptarithm_deduce + 178 equation_numeric_deduce + 49 cryptarithm_guess + 40 equation_numeric_guess) AND a 300-row synth holdout (50/category). Every Group A-D axis is compared against these two numbers."
model: nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
gpus: "4090:3 (24 GB) — user-specified at approval time"
estimated_wall: "~2h (864 + 300 = 1164 prompts × ~6s greedy decode w/ chat template at vLLM throughput)"
approved_by: "user"
approved_at: "2026-05-15"
training_command: |
  # No training — inference only.
eval_command: |
  CUDA_VISIBLE_DEVICES=3 uv run python -m all_hard_categories_plan.ahc.eval \
    --split all_hard_categories_plan/data/splits/holdout_all.parquet \
    --backend vllm \
    --model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 \
    --output all_hard_categories_plan/runs/baseline_4b/eval_real.json \
    --exp-id baseline_4b_real \
    --store-per-row
followup_eval_command: |
  CUDA_VISIBLE_DEVICES=3 uv run python -m all_hard_categories_plan.ahc.eval \
    --split all_hard_categories_plan/data/synth/baseline_holdout.parquet \
    --backend vllm \
    --model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 \
    --output all_hard_categories_plan/runs/baseline_4b/eval_synth.json \
    --exp-id baseline_4b_synth \
    --store-per-row
success_criterion: |
  Two JSONs written; both report per-category accuracy + Wilson 95% CI; the
  six per-category accuracies on real become the AHC anchors. No specific
  threshold — this is measurement.
rollback: |
  rm -rf all_hard_categories_plan/runs/baseline_4b/
---

# Notes

- Pure measurement: no LoRA, no training.
- vLLM is the production engine — same engine Kaggle uses, so the numbers we measure here are directly comparable to leaderboard expectations.
- `enable_thinking=True` on the chat template per the cipher_plan/JOB-001 precedent — Kaggle does this, so any "model emitted a long ramble" is expected, not a bug.
- Two result files: real (ground-truth from train.csv slice) and synth (from our generators). Comparing real-vs-synth baseline gap tells us how much the synth distribution drifts from real before any training.
- Per-row outputs are stored (`--store-per-row`) so axis runs can compare not only accuracies but also which specific rows the baseline gets right vs wrong (qualitative inspection).
- `CUDA_VISIBLE_DEVICES=0` makes vLLM see only the first visible GPU; on the home rig this is whichever GPU you allocate to this job. If approving on a different GPU, change to `CUDA_VISIBLE_DEVICES=<index>` in both eval commands before launching.

# Risks / failure modes

- vLLM Nemotron-H load failure: existing `nemotron_inference_home.py` loads it cleanly with `trust_remote_code=True`; the eval module passes that.
- `enable_thinking=True` outputs are very long; total wall could exceed estimate. If it does, file a follow-up to lower max_tokens or disable thinking; do not block on this run.
- Greedy at temp=0 may show small non-determinism due to vLLM kernels. If observed, document but do not block.

# Result (filled when moved to done/)

- accuracy_real_per_category: TBD
- wilson_lower_real: TBD
- accuracy_synth_per_category: TBD
- per_category_synth_real_gap: TBD
- artifact: all_hard_categories_plan/runs/baseline_4b/
