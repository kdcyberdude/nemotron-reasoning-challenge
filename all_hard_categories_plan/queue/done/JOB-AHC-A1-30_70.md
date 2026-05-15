---
id: JOB-AHC-A1-30_70
axis: A1_data_ratio
variant: 30_70
hypothesis: "Real-heavy mix should transfer best to real holdout but may underperform on synth (which is the easier distribution). Probes whether 'more real = strictly better' or whether some synth is required to broaden coverage."
model: nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
gpus: "<choose at approval, e.g. 5090:4 or 4090:5 — PCI_BUS_ID ordering required>"
estimated_wall: "~1.3h train (3891 rows = 486 effective steps/epoch x 2) + ~25m eval = ~1.8h end-to-end"
training_command: |
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<idx> .venv/bin/python -m all_hard_categories_plan.ahc.train_sft \
    --config all_hard_categories_plan/runs/A1_30_70/config.yaml
eval_command: |
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<idx> .venv/bin/python -m all_hard_categories_plan.ahc.eval \
    --split all_hard_categories_plan/data/splits/holdout_all.parquet \
    --backend vllm \
    --model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 \
    --adapter all_hard_categories_plan/runs/A1_30_70/adapter \
    --output all_hard_categories_plan/runs/A1_30_70/eval_real.json \
    --exp-id A1_30_70_real \
    --store-per-row
followup_eval_command: |
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<idx> .venv/bin/python -m all_hard_categories_plan.ahc.eval \
    --split all_hard_categories_plan/data/synth/baseline_holdout.parquet \
    --backend vllm \
    --model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 \
    --adapter all_hard_categories_plan/runs/A1_30_70/adapter \
    --output all_hard_categories_plan/runs/A1_30_70/eval_synth.json \
    --exp-id A1_30_70_synth \
    --store-per-row
success_criterion: "Real holdout per-category accuracy >= F6 baseline + 5pp on at least 3 of 6 categories AND synth holdout per-category >= F6 + 5pp on at least 3 of 6. Combined report committed to HARD_CATEGORIES_LOG."
rollback: "rm -rf all_hard_categories_plan/runs/A1_30_70/{adapter,checkpoints,eval_*.json,train.log}"
---

# Notes

- 3891 rows total. Real-heavy (~70% real where available). Cipher / bit_manip get a full 800 real rows; cryptarithm/eq_num cats are real-capped at their availability.
- Tests whether the +22-26pp synth-real gap can be closed entirely by relying on real data.

# Risks / failure modes

- The synth fraction is small (200/cat). May underperform on synth holdout.
- Real data for the small `_guess` categories is sparse — the model may overfit those subsets.

# Result
- accuracy_real_per_category: TBD
- accuracy_synth_per_category: TBD
- gate: TBD
- per_category_lift_vs_baseline: TBD
- artifact: all_hard_categories_plan/runs/A1_30_70/

# Result (filled 2026-05-15T08:02:35Z)

- launched_at: 2026-05-15T07:28:49Z (train + eval via /tmp/ahc-A1-recover.sh on GPU 2)
- finished_at: 2026-05-15T07:56:00Z
- gpu_used: GPU 2 (4090, 24 GiB) — sequential after 50_50 and synth_only evals on the same GPU
- training_succeeded: true (10 min train; loss converged)
- gate: ❌ FAIL — see HARD_CATEGORIES_LOG entry EXP-A1-all3 for full per-cat breakdown.
- root_cause: SFT-eats-reasoning (same as the other A1 variants). Real overall regressed -1.74pp; synth -8.00pp.
- artifact: all_hard_categories_plan/runs/A1_30_70/{adapter,eval_real.json,eval_synth.json,train.log,eval_*.log}
