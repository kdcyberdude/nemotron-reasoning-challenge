---
id: JOB-NNN
axis: 0X_<axis_name>
variant: <variant_id>
hypothesis: "One-sentence hypothesis the experiment tests."
model: nemotron-3-nano-4B
gpus: "5090:0"
estimated_wall: 4h
training_command: |
  uv run scripts/train_eqnum.py --axis NN --variant VARIANT ...
eval_command: |
  uv run python -m equation_numeric_guess_plan.eqnum.eval --split <path> --out <path> --exp-id <id> --backend vllm
success_criterion: "Wilson CI lower bound > baseline+5pp on holdout_real"
rollback: "rm -rf equation_numeric_guess_plan/runs/0X_<axis>/<variant>/run-<ts>"
---

# Notes

- Why this variant
- Links to prior runs / research
- Expected failure modes
- Variance estimate (if seed-sensitive)

# Result (filled when moved to done/)

- accuracy_holdout_real: TBD
- wilson_low: TBD
- wilson_high: TBD
- per_operator: TBD
- artifact: equation_numeric_guess_plan/runs/0X_<axis>/<variant>/run-<ts>/
