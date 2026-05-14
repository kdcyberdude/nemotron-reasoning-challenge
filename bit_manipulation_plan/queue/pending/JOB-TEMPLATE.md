---
id: JOB-NNN
axis: 0X_axis_name
variant: variant_id
hypothesis: "One-sentence hypothesis the experiment tests."
model: nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
gpus: "4090:5"                  # exact GPU index (cipher_plan convention)
estimated_wall: 30m
training_command: |
  uv run scripts/train_bitman.py --axis NN --variant VARIANT ...
eval_command: |
  uv run bit_manipulation_plan/inference/run_inference.py \
    --model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 \
    --adapter <out_dir> \
    --eval-set bit_manipulation_plan/eval/held_out_real.csv \
    --output bit_manipulation_plan/eval/results/<job>.json
success_criterion: "Wilson CI lower bound > baseline on held_out_real (>= +N pp)"
rollback: "rm -rf bit_manipulation_plan/axes/0X_axis_name/variant_id/run-<ts>"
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
- regression_delta_on_1406_correct: TBD
- artifact: bit_manipulation_plan/axes/.../run-<ts>/
