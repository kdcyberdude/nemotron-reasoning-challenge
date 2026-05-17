---
id: JOB-017c
axis: 05_grpo
variant: real732_grpo_r4_coldstart_thinking
hypothesis: "JOB-017 and JOB-017b both failed with reward_std=0 throughout — the warmstart SFT adapter biases the model so strongly that all 8 GRPO rollouts produce the same answer at T=0.9/1.0, giving zero reward variance and zero gradient. Entropy DECREASED during JOB-017b 'training', confirming the model became more deterministic. Fix: cold start from base Nemotron-4B (no --init-adapter). The base model has no peaked prior for equation_numeric answers, so at T=1.0 it should produce diverse rollout outputs. Even if base model correctness is low (~5-10% on training puzzles), ~1-in-8 rollouts being correct is enough for GRPO to bootstrap. enable_thinking=True gives budget for diverse CoT chains."
model: nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
gpus: "GPU 5 (RTX 4090, 24 GB) — free (GPU 1 occupied by AHC SFT job)"
estimated_wall: "~30 min model load + ~3-4 h training (300 steps × 8 rollouts × ~500 tok avg, 4090 slower) + 5 min eval"
prereq: "GPU 5 free (4090). No adapter needed — cold start from base. --grad-ckpt for 24 GB headroom."
training_command: |
  cd /home/kd/Desktop/proj/kaggle/nemotron
  export PATH="$HOME/.local/bin:$PATH"
  export CUDA_DEVICE_ORDER=PCI_BUS_ID

  OUT=equation_numeric_guess_plan/runs/05_grpo/real732_grpo_r4_coldstart_thinking
  mkdir -p "$OUT"

  CUDA_VISIBLE_DEVICES=5 uv run python -m equation_numeric_guess_plan.sft.train_eqnum_grpo \
    --corpus      equation_numeric_guess_plan/data/train_for_teacher.jsonl \
    --output-dir  "$OUT" \
    --model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 \
    --rank 4 \
    --alpha 8 \
    --max-steps 300 \
    --lr 5e-5 \
    --num-generations 8 \
    --max-completion-length 1024 \
    --temperature 1.0 \
    --beta 0.01 \
    --batch-size 1 \
    --grad-accum 8 \
    --enable-thinking \
    --grad-ckpt \
    2>&1 | tee "$OUT/train.log"
eval_command: |
  cd /home/kd/Desktop/proj/kaggle/nemotron
  export PATH="$HOME/.local/bin:$PATH"
  export CUDA_DEVICE_ORDER=PCI_BUS_ID

  OUT=equation_numeric_guess_plan/runs/05_grpo/real732_grpo_r4_coldstart_thinking
  for split in holdout_real synthetic_seen_operator synthetic_unseen_operator_family; do
    CUDA_VISIBLE_DEVICES=5 uv run python -m equation_numeric_guess_plan.eqnum.eval \
      --split "equation_numeric_guess_plan/eval/${split}.csv" \
      --out   "$OUT/eval_${split}.json" \
      --exp-id "S05c-grpo-r4-coldstart-${split}" \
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
  PRIMARY: reward_std > 0 appears in training log before step 50 (diversity confirmed).
  reward_mean > 0.15 at some point during training (at least some correct answers found).
  entropy STABLE or INCREASING (vs JOB-017b where entropy decreased — that was a bad sign).
  holdout_real accuracy > 14.67% (surpass JOB-017 baseline).
  DIAGNOSTIC: if reward_std=0 persists past step 50, cold start is also too peaked → abort.
  In that case, consider JOB-017d: increase max_completion_length=2048, temperature=1.2,
  or num_generations=16 to force more rollout diversity.
rollback: "rm -rf equation_numeric_guess_plan/runs/05_grpo/real732_grpo_r4_coldstart_thinking"
---

# Notes

- Key change from JOB-017b: NO --init-adapter (cold start from base Nemotron-4B).
  The warmstart SFT adapter caused mode collapse: all rollouts produced identical answers.
- Temperature raised to 1.0 (from 0.9) for slightly more exploration diversity.
- enable_thinking=True kept: gives budget for diverse CoT chains.
- max_completion_length=1024: allows ~200-800 tokens of thinking + answer.
- Monitor first 10 steps:
  - Good sign: completions/mean_length >> 50 tokens (actual thinking chains forming)
  - Good sign: reward_std > 0 (diverse rollout outcomes)
  - Good sign: entropy stable or rising
  - Bad sign: completions/mean_length stays at 7-10 tokens (same collapse as 017b)
  - Bad sign: entropy immediately decreasing
- If rewards are mostly 0.0 (no boxed format): base model doesn't follow instruction format.
  In that case, a brief format-SFT is needed before GRPO (just 1 epoch on synth data to teach boxed format).
- If rewards oscillate 0.0/0.1 but never 1.0: base model is too weak for training puzzles.
  Consider using holdout_real at T=1.0 to check if base model ever gets any correct.
- GPU 1 (5090, 32 GB): same as JOB-017b, sufficient headroom for thinking rollouts.

# Result (ABORTED after 1 step)

**OUTCOME: ABORTED — base model ignores \\boxed{} format instruction entirely**

- training_steps: 1 (aborted)
- step_time: 384 seconds (6.4 min/step → 32 hours for 300 steps — impractical on 4090)
- reward_mean: 0.0 (no \\boxed{} format at all, not even wrong answers)
- reward_std: 0.0 (all reward=0 → zero variance → zero gradient)
- completions/mean_length: 408.6 tokens (model IS generating thinking chains — diverse multilingual content)
- completions/min_length: 43, max_length: 1024 (real diversity in chain length)
- entropy: 6.392 (very high — model generating quasi-random content)
- root_cause: base Nemotron-4B without SFT does not follow instruction format ("put answer in \\boxed{}")
  The model generates 400+ tokens of multilingual/incoherent text but never produces a \\boxed{} tag.
  Without format compliance, all rewards=0, all advantages=0, no GRPO gradient.
- vs JOB-017 (14.67%): no improvement (aborted, no eval)
- artifact: equation_numeric_guess_plan/runs/05_grpo/real732_grpo_r4_coldstart_thinking/ (partial, 0 steps trained)

**Next**: JOB-017d — warmstart SFT (format compliance) + T=1.5 (flatten peaked distribution for rollout diversity)
