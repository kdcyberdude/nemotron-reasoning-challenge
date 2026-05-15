---
id: JOB-AHC-A1-synth_only
axis: A1_data_ratio
variant: synth_only
hypothesis: "Establishes the floor of synth-only multi-task SFT lift over the F6 baseline (real 6.83%, synth 20.67%). If this doesn't clear +5%/+5%, the synth distribution is too off-distribution from real and Group B/C axes must mix in real data."
model: nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
gpus: "<choose at approval, e.g. 5090:0 or 4090:3 — PCI_BUS_ID ordering required>"
estimated_wall: "~1.5h train + ~25m eval = ~2h end-to-end"
training_command: |
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<idx> .venv/bin/python -m all_hard_categories_plan.ahc.train_sft \
    --config all_hard_categories_plan/runs/A1_synth_only/config.yaml
eval_command: |
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<idx> .venv/bin/python -m all_hard_categories_plan.ahc.eval \
    --split all_hard_categories_plan/data/splits/holdout_all.parquet \
    --backend vllm \
    --model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 \
    --adapter all_hard_categories_plan/runs/A1_synth_only/adapter \
    --output all_hard_categories_plan/runs/A1_synth_only/eval_real.json \
    --exp-id A1_synth_only_real \
    --store-per-row
followup_eval_command: |
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<idx> .venv/bin/python -m all_hard_categories_plan.ahc.eval \
    --split all_hard_categories_plan/data/synth/baseline_holdout.parquet \
    --backend vllm \
    --model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 \
    --adapter all_hard_categories_plan/runs/A1_synth_only/adapter \
    --output all_hard_categories_plan/runs/A1_synth_only/eval_synth.json \
    --exp-id A1_synth_only_synth \
    --store-per-row
success_criterion: "Real holdout per-category accuracy >= F6 baseline + 5pp on at least 3 of 6 categories AND synth holdout per-category >= F6 + 5pp on at least 3 of 6. Combined report committed to HARD_CATEGORIES_LOG."
rollback: "rm -rf all_hard_categories_plan/runs/A1_synth_only/{adapter,checkpoints,eval_*.json,train.log}"
---

# Notes

- 4800 rows (800 synth × 6 categories). At bs=2 ga=4 -> 600 effective steps/epoch x 2 epochs = 1200 steps.
- A1 is the FIRST axis because the +22-26pp synth-vs-real gap from F6 means synth-only-trained axes risk not transferring. If A1_synth_only clears the gate on synth but not real, that diagnoses the issue cleanly.
- LoRA: rank=32 all-linear alpha=64 (locked by user spec).
- Use `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<n>` — mandatory; vLLM's FASTEST_FIRST default mismatched physical GPU indices on JOB-AHC-001.

# Risks / failure modes

- `train_sft.py` invokes vLLM via the TRL SFTTrainer; if Nemotron-H needs custom kwargs (trust_remote_code is already on), watch for model-init errors at startup.
- 4096 max_seq may truncate Nemotron-thinking outputs at train time. If train loss is unstable, lower to 2048 + revisit.
- vLLM eval with --adapter requires `enable_lora=True` and `max_lora_rank>=32`; `make_vllm_backend` already configures both when --adapter is set.

# Result (filled when moved to done/)
- accuracy_real_per_category: TBD
- accuracy_synth_per_category: TBD
- gate: TBD (PASS/FAIL on the +5/+5 criterion)
- per_category_lift_vs_baseline: TBD
- artifact: all_hard_categories_plan/runs/A1_synth_only/
