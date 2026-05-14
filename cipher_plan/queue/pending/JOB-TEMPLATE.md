---
id: JOB-NNN
axis: 0X_axis_name
variant: variant_id
hypothesis: "One-sentence hypothesis the experiment tests."
model: nemotron-3-nano-4B           # or 30B for promotion runs
gpus: 1                             # number AND which (e.g., "5090:0", "4090:1")
estimated_wall: 4h
training_command: |
  uv run scripts/train_cipher.py --axis NN --variant VARIANT ...
eval_command: |
  uv run cipher_plan/eval/score.py --adapter <out_dir> --eval-set both
success_criterion: "Wilson CI lower bound > baseline on held_out_real (>= +5 pp)"
rollback: "rm -rf cipher_plan/axes/0X_axis_name/variant_id/run-<ts>"
---

# Notes

- Why this variant
- Links to prior runs / research
- Expected failure modes
- Variance estimate (if seed-sensitive)

# Result (filled when moved to done/)

- accuracy_held_out_real: TBD
- wilson_lower_bound: TBD
- per_bin_synthetic: TBD
- artifact: cipher_plan/axes/.../run-<ts>/
