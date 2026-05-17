---
id: JOB-013b
axis: 03_synthetic_data
variant: synth5k_v1_cot_r16_e1_fixed
hypothesis: "JOB-013 intended to test CoT SFT but had a silent bug: load_corpus() stripped the 'reasoning' field before build_dataset() could use it, so training was answer-only. This is the first actual CoT SFT experiment. Same synth_v1 5k corpus, r=16 α=32, 1 epoch — only difference is load_corpus now preserves 'reasoning'. If CoT training works, first_seq_len should be ~200+ tokens (vs ~120 for answer-only), train_loss should remain higher at end (~0.8+), and holdout_real should improve over the 8-experiment answer-only ceiling (~16-17%)."
model: nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
gpus: "4090:3 (or next available)"
estimated_wall: 1 min corpus gen (already exists) + 4 min training + 5 min eval = ~10 min
training_command: |
  cd /home/kd/Desktop/proj/kaggle/nemotron
  export PATH="$HOME/.local/bin:$PATH"
  export CUDA_DEVICE_ORDER=PCI_BUS_ID

  # CoT corpus already generated in JOB-013 run dir — reuse it
  CORPUS=equation_numeric_guess_plan/runs/03_synthetic_data/synth5k_v1_cot_r16_e1/train_5k_cot.jsonl
  OUT=equation_numeric_guess_plan/runs/03_synthetic_data/synth5k_v1_cot_r16_e1_fixed

  mkdir -p "$OUT"

  CUDA_VISIBLE_DEVICES=<GPU> uv run python -m equation_numeric_guess_plan.sft.train_eqnum_4b \
    --corpus      "$CORPUS" \
    --output-dir  "$OUT" \
    --model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 \
    --rank 16 \
    --alpha 32 \
    --max-seq 1024 \
    --epochs 1 \
    --lr 2e-4 \
    --warmup-steps 50 \
    --batch-size 4 \
    --grad-accum 2 \
    --seed 42 \
    2>&1 | tee "$OUT/train.log"
eval_command: |
  cd /home/kd/Desktop/proj/kaggle/nemotron
  export PATH="$HOME/.local/bin:$PATH"
  export CUDA_DEVICE_ORDER=PCI_BUS_ID

  OUT=equation_numeric_guess_plan/runs/03_synthetic_data/synth5k_v1_cot_r16_e1_fixed
  for split in holdout_real synthetic_seen_operator synthetic_unseen_operator_family; do
    CUDA_VISIBLE_DEVICES=<GPU> uv run python -m equation_numeric_guess_plan.eqnum.eval \
      --split "equation_numeric_guess_plan/eval/${split}.csv" \
      --out   "$OUT/eval_${split}.json" \
      --exp-id "S03b-cot-${split}" \
      --model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 \
      --adapter "$OUT/adapter" \
      --backend vllm \
      --temperature 0.0 \
      --max-new-tokens 512 \
      --max-model-len 2048 \
      --gpu-memory-utilization 0.9 \
      --chat-template \
      2>&1 | tee -a "$OUT/eval.log"
  done
success_criterion: |
  first_seq_len >> 120 in training logs (confirms CoT traces are being used)
  final train_loss >= 0.8 (CoT targets are harder to fit than bare answers)
  holdout_real > 17.33% (beat the best answer-only result from JOB-013's accidental run)
  Wilson_low > 0.1155.
  Aspirational: holdout_real > 20%, deduce > 27%.
rollback: "rm -rf equation_numeric_guess_plan/runs/03_synthetic_data/synth5k_v1_cot_r16_e1_fixed"
---

# Notes

- CoT corpus reuses JOB-013's `train_5k_cot.jsonl` (already on home rig, 5k rows, 0 fallbacks).
- Key diagnostic to confirm bug is fixed: check "first seq len: ..." in training output. Should be ~200+ for CoT vs ~120 for answer-only.
- If first_seq_len is still ~120, the fix didn't take — check rsync and Python import cache.
- If CoT works and holdout_real > 20%: scale to 20k CoT (run JOB-014b).
- If CoT works but holdout_real <= 17.33%: CoT on synth families doesn't help even when applied correctly.

# Result (filled when moved to done/)

- first_seq_len_check: TBD (diagnostic: confirms CoT vs answer-only)
- training_steps: TBD
- final_loss: TBD
- accuracy_holdout_real: TBD
- wilson_low: TBD
- wilson_high: TBD
- accuracy_holdout_real_deduce: TBD
- accuracy_holdout_real_guess: TBD
- accuracy_synth_seen: TBD
- accuracy_synth_unseen: TBD
- vs JOB-004 (16.67 %): TBD pp
- vs JOB-013 accidental AO (17.33 %): TBD pp
- artifact: equation_numeric_guess_plan/runs/03_synthetic_data/synth5k_v1_cot_r16_e1_fixed/
