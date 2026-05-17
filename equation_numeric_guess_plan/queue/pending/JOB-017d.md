---
id: JOB-017d
axis: 05_grpo
variant: real732_grpo_r4_warmstart_T1p5
hypothesis: "JOB-017c (cold start, T=1.0) confirmed that the base model without SFT ignores the \\boxed{} format instruction entirely — all 732 prompts get reward=0.0, no gradient. JOB-017/017b (warmstart SFT, T=0.9) generated \\boxed{N} format (reward=0.1) but all 8 rollouts identical → zero variance. The two failures point to a temperature sweet spot: warmstart SFT teaches format, higher temperature T=1.5 breaks the determinism. At T=1.5 the logit distribution is flattened ~1.5× more than at T=1.0 — even a peaked SFT model should generate diverse answer tokens across 8 rollouts. enable_thinking=False keeps completions short (7-20 tok), making per-step time fast enough for 300 steps in ~30 min."
model: nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
gpus: "GPU 1 (RTX 5090, 32 GB) — free (AHC SFT job finished)"
estimated_wall: "~30 min model load + ~30-60 min training (300 steps × 8 rollouts × ~15 tok avg at T=1.5) + 5 min eval"
prereq: "GPU 1 free (5090). synth5k_r16_e1 adapter for warm start."
training_command: |
  cd /home/kd/Desktop/proj/kaggle/nemotron
  export PATH="$HOME/.local/bin:$PATH"
  export CUDA_DEVICE_ORDER=PCI_BUS_ID

  OUT=equation_numeric_guess_plan/runs/05_grpo/real732_grpo_r4_warmstart_T1p5
  mkdir -p "$OUT"

  CUDA_VISIBLE_DEVICES=1 uv run python -m equation_numeric_guess_plan.sft.train_eqnum_grpo \
    --corpus      equation_numeric_guess_plan/data/train_for_teacher.jsonl \
    --output-dir  "$OUT" \
    --model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 \
    --init-adapter equation_numeric_guess_plan/runs/03_synthetic_data/synth5k_r16_e1/adapter \
    --rank 4 \
    --alpha 8 \
    --max-steps 300 \
    --lr 5e-5 \
    --num-generations 8 \
    --max-completion-length 512 \
    --temperature 1.5 \
    --beta 0.01 \
    --batch-size 1 \
    --grad-accum 8 \
    2>&1 | tee "$OUT/train.log"
eval_command: |
  cd /home/kd/Desktop/proj/kaggle/nemotron
  export PATH="$HOME/.local/bin:$PATH"
  export CUDA_DEVICE_ORDER=PCI_BUS_ID

  OUT=equation_numeric_guess_plan/runs/05_grpo/real732_grpo_r4_warmstart_T1p5
  for split in holdout_real synthetic_seen_operator synthetic_unseen_operator_family; do
    CUDA_VISIBLE_DEVICES=1 uv run python -m equation_numeric_guess_plan.eqnum.eval \
      --split "equation_numeric_guess_plan/eval/${split}.csv" \
      --out   "$OUT/eval_${split}.json" \
      --exp-id "S05d-grpo-r4-T1p5-${split}" \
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
  PRIMARY: reward_std > 0 appears before step 20 AND entropy stays stable or increases.
  reward_mean > 0.15 at some point during training.
  holdout_real > 14.67% (JOB-017 baseline).
  DIAGNOSTIC: Monitor first 5 steps for format compliance:
    - If reward_mean ≈ 0.1 and reward_std > 0: T=1.5 worked! GRPO is learning.
    - If reward_mean = 0.1 and reward_std = 0: T=1.5 is still too low, try T=2.0.
    - If reward_mean = 0.0: T=1.5 broke format compliance, try T=1.2.
rollback: "rm -rf equation_numeric_guess_plan/runs/05_grpo/real732_grpo_r4_warmstart_T1p5"
---

# Notes

- Key change from JOB-017: temperature raised from 0.9 → 1.5 (flatter distribution → more rollout diversity).
- No --enable-thinking: at T=1.5 answer-only mode keeps completions short (~15-20 tok) → fast steps.
  The thinking mode showed empty thinking blocks (7-8 tok) regardless of temperature — adding it here
  would only add `</think>` overhead without real CoT diversity.
- Warmstart kept: synth5k_r16_e1 adapter teaches \\boxed{} format. Without it, base model ignores
  format instruction entirely (JOB-017c: all reward=0, no learning).
- Why T=1.5 should work: at T=0.9 the SFT model's logit peak is amplified (peaks sharpened).
  At T=1.5, logits divided by 1.5 — answer-token probabilities become ~p^(1/1.5) ≈ more uniform.
  A model with 90% probability on answer token 'A' at T=1.0 has ~87% at T=1.5 — still peaked.
  But a model with 99.9% probability on 'A' at T=1.0 has ~99.3% at T=1.5 — still peaked.
  Hmm — the issue might be that the model is extremely peaked (>99.9% confidence on wrong answer).
  If so, T=1.5 won't help much. Diagnostic: look at reward_std IMMEDIATELY at step 1.
- Abort criterion: if after 10 steps reward_std is still 0.00 throughout, abort.
  In that case, try JOB-017e: warmstart + T=2.0 + checking whether format is maintained.
- GPU 1 (5090, 32 GB): freed after AHC SFT completed. No grad-ckpt needed on 5090.
- max_completion_length=512: answer-only mode, consistent with JOB-017.

# Result (filled when moved to done/)

- training_steps: TBD
- reward_std_appeared: TBD (step N or never)
- reward_std_at_step_5: TBD
- reward_mean_at_step_5: TBD
- reward_mean_peak: TBD
- entropy_trend: TBD (increasing/stable/decreasing)
- accuracy_holdout_real: TBD
- wilson_low: TBD
- wilson_high: TBD
- accuracy_synth_seen: TBD
- accuracy_synth_unseen: TBD
- vs JOB-017 (14.67%): TBD pp
- artifact: equation_numeric_guess_plan/runs/05_grpo/real732_grpo_r4_warmstart_T1p5/
