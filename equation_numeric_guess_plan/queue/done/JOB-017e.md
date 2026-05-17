---
id: JOB-017e
axis: 05_grpo
variant: real732_grpo_r4_warmstart_T1p5_1000steps
hypothesis: "JOB-017d (warmstart + T=1.5, 300 steps) produced real GRPO learning signal (reward_std>0 from step 1, reward=1.0 achieved at step 38) but only ~48 correct rollouts total and 0 holdout improvement. The 300 steps covered only 41% of the 732-puzzle corpus once; the 48 correct-answer gradient updates were insufficient to shift the model's general rule-induction capability. JOB-017e extends to 1000 steps: covering the corpus 1.4×, producing ~160 correct rollouts. If the model needs N correct-rollout gradient steps to generalize the meta-skill (and N > 48 but N ≤ 160), this will show improvement. If still 0 pp improvement, the fundamental limit is that each correct rollout teaches puzzle-specific memorization, not transferable rule-induction skill — in that case, GRPO alone is insufficient and a different approach is needed."
model: nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
gpus: "GPU 1 (RTX 5090, 32 GB)"
estimated_wall: "~5 min model load + ~27 min training (1000 steps × ~1.6 sec/step on 5090) + 5 min eval"
prereq: "GPU 1 free (5090). synth5k_r16_e1 adapter at equation_numeric_guess_plan/runs/03_synthetic_data/synth5k_r16_e1/adapter."
training_command: |
  cd /home/kd/Desktop/proj/kaggle/nemotron
  export PATH="$HOME/.local/bin:$PATH"
  export CUDA_DEVICE_ORDER=PCI_BUS_ID

  OUT=equation_numeric_guess_plan/runs/05_grpo/real732_grpo_r4_warmstart_T1p5_1000steps
  mkdir -p "$OUT"

  CUDA_VISIBLE_DEVICES=1 uv run python -m equation_numeric_guess_plan.sft.train_eqnum_grpo \
    --corpus      equation_numeric_guess_plan/data/train_for_teacher.jsonl \
    --output-dir  "$OUT" \
    --model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 \
    --init-adapter equation_numeric_guess_plan/runs/03_synthetic_data/synth5k_r16_e1/adapter \
    --rank 4 \
    --alpha 8 \
    --max-steps 1000 \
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

  OUT=equation_numeric_guess_plan/runs/05_grpo/real732_grpo_r4_warmstart_T1p5_1000steps
  for split in holdout_real synthetic_seen_operator synthetic_unseen_operator_family; do
    CUDA_VISIBLE_DEVICES=1 uv run python -m equation_numeric_guess_plan.eqnum.eval \
      --split "equation_numeric_guess_plan/eval/${split}.csv" \
      --out   "$OUT/eval_${split}.json" \
      --exp-id "S05e-grpo-r4-T1p5-1k-${split}" \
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
  PRIMARY: holdout_real > 14.67% (JOB-017d baseline — must surpass the 300-step result).
  Meaningful: holdout_real > 17% (+2.33 pp) to confirm meaningful improvement.
  DIAGNOSTIC: Compare accuracy at checkpoint-500 vs checkpoint-1000 to see if training curve is rising.
  If holdout_real still ≈ 14.67% at 1000 steps: GRPO is memorizing training puzzles, not learning
  general rule-induction. In that case, pivot to JOB-017f: STaR-style self-play SFT using the
  ~160 correct rollouts to fine-tune directly on model's discovered solutions.
  If holdout_real > 14.67% but < 17%: log improvement and continue to JOB-017g (3000 steps).
rollback: "rm -rf equation_numeric_guess_plan/runs/05_grpo/real732_grpo_r4_warmstart_T1p5_1000steps"
---

# Notes

- Identical hyperparameters to JOB-017d except max-steps 300 → 1000.
- The 1000-step budget:
  - Corpus size: 732 puzzles
  - Prompts seen: 1000 (sampled with replacement from 732)
  - ~1.4 passes through the corpus
  - Expected correct rollouts: 1000 × 8 × 0.02 ≈ 160 (based on JOB-017d avg reward uplift)
- Decision boundary after eval:
  - holdout_real > 14.67%: GRPO is generalizing (slowly); continue to 3000 steps
  - holdout_real = 14.67%: fundamental ceiling hit; pivot to STaR/SFT approach
  - holdout_real < 14.67%: GRPO is hurting (unlikely but possible); investigate learning rate
- Also evaluate checkpoint-500 to see learning trajectory (rising vs flat).
- Wall time: ~32 min training + 10 min eval on GPU 1 (5090).

# Result

**OUTCOME: ABORTED at step 217 — diversity collapsed at step 18, entropy collapsing to 0.31**

- training_steps: 217 (aborted)
- reward_std_appeared: step 2 (reward_std=0.03536)
- diversity_steps: steps 1-18 only (reward_std>0 for ~11/18 of those steps)
- reward_mean_peak: 0.0875 (steps 2,5,8,9,12,15,16,18 — diversity was WRONG kind: format-missing vs format-present, NOT correct-answer vs wrong-answer rollouts)
- correct_rollouts_seen: 0 (reward never reached 1.0 — no puzzle was ever solved correctly)
- frac_steps_with_diversity_full_run: ~5% (only first 18 of 217 steps had std>0)
- entropy_trend: collapsing fast — 1.382 at step 1, 0.773 at step 102, 0.31 at step 141
- vs JOB-017d: JOB-017d reached reward=1.0 at step 38, JOB-017e never did
- root_cause: wrong kind of diversity — rollouts varied between reward=0.0 (no boxed format) and reward=0.1 (wrong boxed) but never produced reward=1.0 (correct answer). GRPO gradient from this diversity taught the model to always produce boxed format (eliminating 0.0 rewards), which converged fully by step 18. Result: deterministic wrong-boxed answers, zero GRPO gradient for remaining steps.
- vs JOB-017d contrast: JOB-017d's early steps produced reward=0.325 (correct answers found). JOB-017e's early steps never exceeded reward=0.0875. The random prompt ordering in JOB-017e didn't encounter any puzzles the model could solve at T=1.5.
- artifact: equation_numeric_guess_plan/runs/05_grpo/real732_grpo_r4_warmstart_T1p5_1000steps/ (checkpoints at 100, 200 only)

**Analysis**: With 14.67% holdout accuracy on real puzzles, the model needs to randomly encounter a solvable puzzle in the first ~18 GRPO steps. With 300 training puzzles and only ~14% solvable, the probability of finding ≥1 correct rollout in 18 steps is ~(1-(0.86)^18) ≈ 92%. But conditioned on the specific rollout diversity at T=1.5, the actual probability was much lower. JOB-017d succeeded by luck; JOB-017e didn't. GRPO on real puzzles is stochastic and unreliable.

**Next**: JOB-017f — GRPO on SYNTHETIC training data (synth_v1.jsonl, 50k examples) where model achieves 46.40% baseline accuracy. With 46% per-rollout correct probability, 8 rollouts per step gives ~99%+ chance of ≥1 correct rollout → reliable GRPO gradient. Tests whether synthetic GRPO learning generalizes to holdout_real.
