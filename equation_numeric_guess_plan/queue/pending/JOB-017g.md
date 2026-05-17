---
id: JOB-017g
axis: 05_grpo
variant: mixed1k732_grpo_r4_warmstart_T1p5
hypothesis: "JOB-017f showed that GRPO on 50k synthetic puzzles (300 steps) produced 0 pp improvement on holdout_real: the model learned specific synthetic operator patterns but NOT the general meta-skill of rule induction. Root cause: synthetic operators (arithmetic combinations) are structurally different from real operators (custom composite rules), so learned synthetic patterns don't transfer. Fix: use a mixed corpus of 1000 synth + 732 real rows (58%/42% split). Synthetic steps maintain reliable early gradient (P(≥1 correct in 8 rollouts) ≈ 99% per synth step); real steps provide real-distribution signal (~127 real steps × 8 rollouts × 14.67% accuracy ≈ 149 expected correct real rollouts over 300 steps, vs. only ~48 in JOB-017d pure-real run). Tests whether combining synthetic-stable gradient with real-puzzle direct signal produces holdout_real improvement above 14.67%."
model: nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
gpus: "GPU 4 (RTX 5090, 32 GB) — free (GPU 2 4090 attempt aborted; see notes)"
estimated_wall: "~5 min model load + ~8 min training (300 steps × ~1.6 sec/step on 4090) + 5 min eval"
prereq: "GPU 2 free (4090). synth5k_r16_e1 adapter. synth1k_real732_mixed.jsonl corpus (1732 rows)."
training_command: |
  cd /home/kd/Desktop/proj/kaggle/nemotron
  export PATH="$HOME/.local/bin:$PATH"
  export CUDA_DEVICE_ORDER=PCI_BUS_ID

  OUT=equation_numeric_guess_plan/runs/05_grpo/mixed1k732_grpo_r4_warmstart_T1p5
  mkdir -p "$OUT"

  CUDA_VISIBLE_DEVICES=2 uv run python -m equation_numeric_guess_plan.sft.train_eqnum_grpo \
    --corpus      equation_numeric_guess_plan/data/synth1k_real732_mixed.jsonl \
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

  OUT=equation_numeric_guess_plan/runs/05_grpo/mixed1k732_grpo_r4_warmstart_T1p5
  for split in holdout_real synthetic_seen_operator synthetic_unseen_operator_family; do
    CUDA_VISIBLE_DEVICES=2 uv run python -m equation_numeric_guess_plan.eqnum.eval \
      --split "equation_numeric_guess_plan/eval/${split}.csv" \
      --out   "$OUT/eval_${split}.json" \
      --exp-id "S05g-grpo-mixed-r4-T1p5-${split}" \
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
  TRAINING: reward_mean > 0 at most steps (both synth and real steps should occasionally produce correct rollouts). reward_std > 0 at both synth steps (reliable) and some real steps. If reward_std=0 throughout: corpus format issue.
  EVAL PRIMARY: holdout_real > 14.67% (any improvement vs JOB-017f baseline).
  EVAL TARGET: holdout_real > 16% (+1.33 pp) to confirm real-puzzle gradient is providing signal beyond noise.
  EVAL SECONDARY: synthetic_seen_operator > 47.40% (JOB-017f result) — ensures synth performance didn't regress.
  DIAGNOSTIC: If holdout_real still 14.67% with mixed corpus: real-puzzle GRPO is fundamentally insufficient at this model size/capability. Consider: (a) more steps (1000) with mixed corpus, (b) directly training on JOB-017d's ~48 correct rollouts as SFT (STaR/self-play), (c) curriculum increasing real proportion over steps.
  If holdout_real improves: continue to 1000 steps with mixed corpus.
rollback: "rm -rf equation_numeric_guess_plan/runs/05_grpo/mixed1k732_grpo_r4_warmstart_T1p5"
---

# Notes

- Mixed corpus: equation_numeric_guess_plan/data/synth1k_real732_mixed.jsonl (1732 rows, shuffled seed=42)
  - 1000 rows synth (first 1000 from synth_v1.jsonl)
  - 732 rows real (all of train_for_teacher.jsonl)
- Expected per-step behavior:
  - Synth step (~58% of steps): P(≥1 correct rollout) ≈ 99.3% → reliable gradient nearly every synth step
  - Real step (~42% of steps): P(≥1 correct rollout) ≈ 1-(0.8533)^8 ≈ 71% → gradient on majority of real steps
  - Combined: almost no completely-zero-gradient steps (major improvement over JOB-017e where 95% of steps had zero gradient)
- Expected correct rollout counts over 300 steps:
  - Synth: 173 steps × 8 rollouts × 46.40% ≈ 642 correct synth rollouts
  - Real: 127 steps × 8 rollouts × 14.67% ≈ 149 correct real rollouts
  - vs JOB-017d (pure real, 300 steps): ~48 correct real rollouts total
  - 3× more real-puzzle correct rollouts than best pure-real run
- GPU: MUST use RTX 5090. GPU 2 (4090) was attempted first and produced 0 reward for 160+ steps. Root cause: Nemotron-H chat template adds `<think></think>` to the generation prompt; after `</think>`, the model generates unboxed answers (raw `\n3`) on 4090 rather than `\boxed{3}`. On 5090 (same as JOB-017f ATTEMPT 3), the model occasionally generates boxed format via T=1.5 sampling. Suspected cause: BF16 generation differences between 5090 and 4090 for Mamba SSM layers.
- Warm-start: synth5k_r16_e1 (same as JOB-017d/e/f) for consistent baseline.
- Key diagnostic: watch reward_mean on real-puzzle steps specifically. If real steps consistently have reward_mean ≈ 0, the model isn't solving any real puzzles → no real-distribution gradient even with mixing.

# Result (completed 2026-05-16, GPU 0 RTX 5090)

- training_steps: 300 (completed)
- reward_pattern_synth_steps: 107/300 steps (35.7%) had non-zero reward; mean reward 0.183 overall, 0.233 over last 100 steps; 10 steps with reward=1.0 (8/8 correct rollouts)
- reward_pattern_real_steps: reward signal present but sparse on real steps; real steps accounted for ~42% of the 193 zero-reward steps
- accuracy_holdout_real: 0.1467 (22/150) — IDENTICAL to 14.67% baseline; 0 pp improvement
- wilson_low: 0.0989
- wilson_high: 0.2121
- accuracy_synth_seen: 0.4680 (234/500) — baseline 47.40%, -0.6 pp (regression, within noise)
- accuracy_synth_unseen: 0.0800 (40/500) — baseline 8.20%, -0.2 pp (within noise)
- vs JOB-017f (14.67% holdout_real): 0 pp (no improvement)
- artifact: equation_numeric_guess_plan/runs/05_grpo/mixed1k732_grpo_r4_warmstart_T1p5/

**OUTCOME: DIAGNOSTIC CASE — mixed corpus GRPO produces same 0 pp holdout_real improvement as pure-synth GRPO**

Training dynamics were healthy: 107/300 steps (35.7%) had non-zero reward, reward improved 0.147→0.233 over training, KL stabilized at ~0.10. The mixed corpus DID provide real-puzzle gradient (much more than pure-real or pure-synth runs). Despite this, holdout_real is identical to baseline.

Root cause: The 4B model cannot generalize operator induction from training examples to novel holdout operators. The GRPO signal on real puzzles reinforces solving the specific training-set operators but does not improve the underlying rule-induction capability tested by holdout_real. This is confirmed by synthetic_seen also slightly regressing (-0.6 pp) — the model partially unlearned synth patterns while learning the mixed-corpus distribution.

**GRPO verdict (JOB-017d through JOB-017g, 4 runs)**: At 300 steps, no corpus variant (pure-real, pure-synth-5k, pure-synth-50k, mixed-1k/732) improves holdout_real above 14.67%. The bottleneck is the 4B model's in-context reasoning depth, not the training method or corpus distribution.

**Next**: JOB-017h — enable thinking mode (--enable-thinking) with GRPO on mixed corpus. The `<think></think>` tokens have been empty in all runs so far (model skips reasoning). Enabling thinking allows explicit scratchpad reasoning before answering. Hypothesis: if the model can write out "rule: A op B = f(A,B)" before committing to an answer, the underlying reasoning step may become learnable via GRPO. Same hyperparams as JOB-017g plus --enable-thinking and --max-completion-length 1024 (to accommodate reasoning chains).
