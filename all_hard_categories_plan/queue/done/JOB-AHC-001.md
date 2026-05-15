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

# Result

- launched_at: 2026-05-15T00:29:50Z
- finished_at: 2026-05-15T00:51:00Z (approximate; eval_synth.json mtime 06:22 local)
- wall_real_phase: 918s (~15m for 864 prompts → ~1.06s/prompt)
- wall_synth_phase: 363s (~6m for 300 prompts → ~1.21s/prompt)
- gpu_actually_used: 4090 at PCI index 3 (24 GiB) — required `CUDA_DEVICE_ORDER=PCI_BUS_ID` to override vLLM's `FASTEST_FIRST` default which had picked a busy 5090
- accuracy_real_overall: 6.83% (59/864), Wilson 95% [5.33, 8.71]
- accuracy_real_per_category:
    cipher: 0.00% (0/200) — Wilson [0.00, 1.88]
    bit_manipulation: 8.00% (16/200) — Wilson [4.98, 12.60]
    equation_numeric_deduce: 21.91% (39/178) — Wilson [16.46, 28.54]
    equation_numeric_guess: 7.50% (3/40) — Wilson [2.58, 19.86]
    cryptarithm_deduce: 0.51% (1/197) — Wilson [0.09, 2.82]
    cryptarithm_guess: 0.00% (0/49) — Wilson [0.00, 7.27]
- accuracy_synth_overall: 20.67% (62/300), Wilson 95% [16.47, 25.61]
- accuracy_synth_per_category:
    cipher: 2.00% (1/50)
    bit_manipulation: 30.00% (15/50)
    equation_numeric_deduce: 48.00% (24/50)
    equation_numeric_guess: 6.00% (3/50)
    cryptarithm_deduce: 24.00% (12/50)
    cryptarithm_guess: 14.00% (7/50)
- per_category_synth_real_gap_pp:
    cipher: +2.00 (both ~zero)
    bit_manipulation: +22.00 (synth easier)
    equation_numeric_deduce: +26.09 (synth easier)
    equation_numeric_guess: -1.50 (essentially same)
    cryptarithm_deduce: +23.49 (synth easier)
    cryptarithm_guess: +14.00
- key_findings:
    1. Cipher 0/200 on real — model decodes ZERO real cipher problems. Highest-priority lift target.
    2. Cryptarithm essentially zero on real (0.51% deduce, 0.00% guess).
    3. Synth-vs-real gap +22 to +26pp on bit_manip / eq_num_d / crypta_d → generators are too easy.
- artifact: all_hard_categories_plan/runs/baseline_4b/eval_real.json + eval_synth.json + eval_real.log + eval_synth.log
- log_entry: HARD_CATEGORIES_LOG.md → ## EXP-F6-baseline_4b
