---
id: JOB-017b
axis: 05_grpo
variant: real732_grpo_r4_thinking_warmstart
hypothesis: "JOB-017 showed that answer-only GRPO (enable_thinking=False) produces zero reward variance: the warmstart SFT model at T=0.9 generates the same wrong boxed answer for all 8 rollouts of any prompt → GRPO advantage=0 always → no learning. Root cause: the model is too peaked/deterministic in its answer generation mode. Fix: enable thinking mode (enable_thinking=True) so each rollout generates a different chain-of-thought, producing diverse candidate answers. Even if only 1-in-8 CoT chains reaches the correct answer, the reward variance (1.0 vs 0.1 vs 0.0) allows GRPO to learn. max_completion_length=1024 gives budget for thinking (~200 tokens) + answer (~10 tokens)."
model: nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
gpus: "GPU 1 (RTX 5090, 32 GB) — more headroom for longer completions from thinking mode"
estimated_wall: "~30 min model load + ~3 h training (300 steps × 8 rollouts × ~500 tok avg) + 5 min eval"
prereq: "GPU 1 free (5090 just freed after JOB-017 eval). synth5k_r16_e1 adapter for warm start."
training_command: |
  cd /home/kd/Desktop/proj/kaggle/nemotron
  export PATH="$HOME/.local/bin:$PATH"
  export CUDA_DEVICE_ORDER=PCI_BUS_ID

  OUT=equation_numeric_guess_plan/runs/05_grpo/real732_grpo_r4_thinking_warmstart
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
    --max-completion-length 1024 \
    --temperature 0.9 \
    --beta 0.01 \
    --batch-size 1 \
    --grad-accum 8 \
    --enable-thinking \
    2>&1 | tee "$OUT/train.log"
eval_command: |
  cd /home/kd/Desktop/proj/kaggle/nemotron
  export PATH="$HOME/.local/bin:$PATH"
  export CUDA_DEVICE_ORDER=PCI_BUS_ID

  OUT=equation_numeric_guess_plan/runs/05_grpo/real732_grpo_r4_thinking_warmstart
  for split in holdout_real synthetic_seen_operator synthetic_unseen_operator_family; do
    CUDA_VISIBLE_DEVICES=<GPU> uv run python -m equation_numeric_guess_plan.eqnum.eval \
      --split "equation_numeric_guess_plan/eval/${split}.csv" \
      --out   "$OUT/eval_${split}.json" \
      --exp-id "S05b-grpo-r4-thinking-${split}" \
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
  PRIMARY: reward_std > 0 appears in training log before step 50 (reward diversity confirmed).
  reward_mean > 0.15 at some point during training (at least some correct answers found).
  holdout_real accuracy > 20% (surpass 14.67% JOB-017 baseline).
  DIAGNOSTIC: If reward_std stays 0 throughout, warmstart+thinking is also failing.
  In that case, try JOB-017c (cold start + thinking, no warmstart).
rollback: "rm -rf equation_numeric_guess_plan/runs/05_grpo/real732_grpo_r4_thinking_warmstart"
---

# Notes

- Key change from JOB-017: --enable-thinking flag sets enable_thinking=True in load_prompts().
  This changes the chat template to allow the model to generate <think>...</think> chains
  before the boxed answer, creating diverse reasoning paths across 8 rollouts.
- max_completion_length=1024: gives ~200-800 tokens of thinking + ~10 tokens for \boxed{N}.
- Reward function unchanged: extract_boxed() finds the LAST \boxed{} in each completion,
  which is the model's final answer after the thinking chain.
- Warmstart kept: the SFT adapter (trained in answer-only mode) still biases the model
  toward the equation_numeric domain, but thinking mode overrides the output style.
- Monitor first 10 steps: if completions/mean_length stays at 8-10 tokens (same as JOB-017),
  thinking mode is NOT activating — abort and debug chat template.
  Expected with thinking: mean_length >> 50 tokens.
- If reward_std=0 persists past step 50: try JOB-017c (cold start from base, no warmstart).
- GPU 1 (5090, 32 GB): chosen over 4090 (24 GB) because thinking-mode rollouts use more
  KV cache memory. The 5090 has enough headroom.

# Result (moved to done/)

**OUTCOME: FAILED — same reward collapse as JOB-017 (thinking mode did NOT help with warmstart)**

- training_steps: 300
- reward_std_appeared: never (reward_std=0 all 300 steps, frac_reward_zero_std=1 throughout)
- first_correct_step: never (reward_mean=0.10 throughout, reward never reached 1.0)
- final_reward_mean: 0.10
- completions/mean_length: 7.25–7.75 tokens (thinking block immediately closes: `</think>\boxed{N}`)
- entropy: dropped 0.60 → 0.40 (model became MORE peaked during "training" — KL-only push)
- kl: 0.58–0.68
- accuracy_holdout_real: not evaluated (no GRPO learning occurred, expected ~14.67% same as JOB-017)
- vs JOB-017 (14.67%): 0 pp (same failure mode)
- root_cause: warmstart SFT biases model so strongly that even with enable_thinking=True and T=0.9,
  all 8 rollouts produce identical `</think>\boxed{N}` (7-8 tokens) for any given prompt.
  The thinking chain immediately closes (`<think></think>`) — no actual CoT diversity.
  Entropy DECREASING during training confirms model becoming more deterministic, not less.
- artifact: equation_numeric_guess_plan/runs/05_grpo/real732_grpo_r4_thinking_warmstart/

**Next**: JOB-017c — cold start (no warmstart SFT), enable_thinking=True, T=1.0.
  Base model has no peaked prior → higher diversity across 8 rollouts → non-zero reward variance.
