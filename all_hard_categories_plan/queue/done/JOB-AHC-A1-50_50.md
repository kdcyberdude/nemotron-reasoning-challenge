---
id: JOB-AHC-A1-50_50
axis: A1_data_ratio
variant: 50_50
hypothesis: "Balanced synth+real mix should bridge the +22-26pp synth-real gap. Expected to beat synth_only on real holdout but possibly trail it on synth holdout."
model: nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
gpus: "<choose at approval, e.g. 5090:1 or 4090:3 — PCI_BUS_ID ordering required>"
estimated_wall: "~1.4h train (4211 rows = 526 effective steps/epoch x 2) + ~25m eval = ~1.9h end-to-end"
training_command: |
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<idx> .venv/bin/python -m all_hard_categories_plan.ahc.train_sft \
    --config all_hard_categories_plan/runs/A1_50_50/config.yaml
eval_command: |
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<idx> .venv/bin/python -m all_hard_categories_plan.ahc.eval \
    --split all_hard_categories_plan/data/splits/holdout_all.parquet \
    --backend vllm \
    --model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 \
    --adapter all_hard_categories_plan/runs/A1_50_50/adapter \
    --output all_hard_categories_plan/runs/A1_50_50/eval_real.json \
    --exp-id A1_50_50_real \
    --store-per-row
followup_eval_command: |
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<idx> .venv/bin/python -m all_hard_categories_plan.ahc.eval \
    --split all_hard_categories_plan/data/synth/baseline_holdout.parquet \
    --backend vllm \
    --model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 \
    --adapter all_hard_categories_plan/runs/A1_50_50/adapter \
    --output all_hard_categories_plan/runs/A1_50_50/eval_synth.json \
    --exp-id A1_50_50_synth \
    --store-per-row
success_criterion: "Real holdout per-category accuracy >= F6 baseline + 5pp on at least 3 of 6 categories AND synth holdout per-category >= F6 + 5pp on at least 3 of 6. Combined report committed to HARD_CATEGORIES_LOG."
rollback: "rm -rf all_hard_categories_plan/runs/A1_50_50/{adapter,checkpoints,eval_*.json,train.log}"
---

# Notes

- 4211 rows total. Per-category: cipher / bit_manip / eq_num_d / crypta_d each 400 synth + 400 real = 800; the two _guess categories are real-capped at 96 / 115.
- Real-data inclusion of ~50% should help the cipher (real 0% baseline) and cryptarithm (real ~0%) categories disproportionately because they're farthest from synth.
- Same LoRA + training config as A1_synth_only — comparison is pure data-mix.

# Risks / failure modes

- The two `_guess` categories are under-represented (496 / 515 rows vs 800 for the others). The gate counts per-category, so weak performance on these specific categories is more likely. Accept if other 4 cats pass; address with A3 / A4 follow-ups.

# Result
- accuracy_real_per_category: TBD
- accuracy_synth_per_category: TBD
- gate: TBD
- per_category_lift_vs_baseline: TBD
- artifact: all_hard_categories_plan/runs/A1_50_50/

# Result (filled 2026-05-15T08:02:11Z)

- launched_at: 2026-05-15T06:53:49Z (initial), 2026-05-15T07:28:49Z (eval re-run)
- finished_at: 2026-05-15T08:00:00Z (after eval recovery on GPU 2)
- gpu_used: initially GPU 2/5 for train; then GPU 2 for eval recovery (via /tmp/ahc-A1-recover.sh)
- training_succeeded: true (train_loss converged; adapter saved)
- eval_first_attempt: FAILED silently — vLLM gpu_memory_utilization=0.9 OOM crash on first prefill batch under LoRA + Nemotron-H. Patched eval.py to default 0.80 (commit 9c1eb12); re-ran cleanly.
- gate: ❌ FAIL — see HARD_CATEGORIES_LOG entry EXP-A1-all3 for full per-cat breakdown.
- root_cause: SFT-eats-reasoning. Training on prompt→\boxed{answer} (no CoT) collapsed output lengths 2-100x and destroyed Nemotron's reasoning. Strongest baseline category eq_num_d regressed -10pp; cipher/cryptarithm stayed at 0%.
- artifact: all_hard_categories_plan/runs/A1_50_50/{adapter,eval_real.json,eval_synth.json,train.log,eval_*.log}
