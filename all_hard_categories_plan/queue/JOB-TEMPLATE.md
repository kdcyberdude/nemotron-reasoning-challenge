---
id: JOB-AHC-NNN
axis: <group_axis e.g. A1_data_ratio>
variant: <variant_id e.g. 50_50_synth_real>
hypothesis: "One-sentence hypothesis the experiment tests."
model: nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16     # or 30B for promotion runs
gpus: "<which: e.g. 5090:0 or 4090:5>"
estimated_wall: <e.g. 4h>
training_command: |
  uv run python -m all_hard_categories_plan.ahc.train_sft \
    --config all_hard_categories_plan/runs/<exp-id>/config.yaml
eval_command: |
  uv run python -m all_hard_categories_plan.ahc.eval \
    --adapter all_hard_categories_plan/runs/<exp-id>/adapter/ \
    --eval-set real+synth \
    --output all_hard_categories_plan/runs/<exp-id>/eval.json
success_criterion: "Wilson 95% CI lower bound > baseline upper bound on real holdout AND synth holdout (>= +5pp each)"
rollback: "rm -rf all_hard_categories_plan/runs/<exp-id>/"
---

# Notes

- Why this variant
- Links to prior runs / research
- Expected failure modes
- Variance estimate (if seed-sensitive)

# Risks / failure modes

- ...

# Result (filled when moved to done/)

- accuracy_held_out_real: TBD
- wilson_lower_real: TBD
- accuracy_synth_per_bin: TBD
- per_category_lift: TBD
- artifact: all_hard_categories_plan/runs/<exp-id>/
