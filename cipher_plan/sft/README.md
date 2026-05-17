# Cipher Sub-Score Improvement — Initiative Tracker

**Goal**: raise cipher-category accuracy on the NVIDIA Nemotron-3-Nano-30B Reasoning Challenge.
**Proxy**: Nemotron-3-Nano-4B (same tokenizer).
**Deadline**: 2026-06-15 final submission.
**Workflow**: all axis experiments train + eval on 4B locally (home rig). The 30B model trains only as the final combined-recipe run on cloud GPUs.
**Spec**: [docs/superpowers/specs/2026-05-15-cipher-axes-plan-design.md](../docs/superpowers/specs/2026-05-15-cipher-axes-plan-design.md)
**Implementation plan**: [docs/superpowers/plans/2026-05-15-cipher-axes-plan.md](../docs/superpowers/plans/2026-05-15-cipher-axes-plan.md)

## State

| Axis | Status | Winner so far | Notes |
|---|---|---|---|
| 0 — Baseline + forensics | done | base 4B 5.05% (10/198) | held_out_real, Wilson [0.028, 0.091] |
| 1 — CoT structure | deferred | — | folded into Axis 4 minimal-supervision |
| 2 — Tokenization handling | pending | — | — |
| 3 — Synthetic data generator | pending | — | — |
| 4 — SFT mode | plateaued | answer-only r=4 7.58% | SFT ceiling confirmed; corpus expansion also regressed |
| 5 — RL GRPO | active | — | JOB-013 (max_steps test) pending; GRPO pivot planned |
| 6 — Internal verification CoT | pending | — | API budget pending |
| 7 — Distillation teacher | pending | — | API budget pending |
| Combination phase | pending | — | — |

## Key finding (2026-05-15, post JOB-008)

**The bottleneck is termination, not reasoning.** Diagnostic on the 198 held-out
predictions of JOB-008 (the only SFT lift so far):

| bucket       | count | %     | median output |
|--------------|------:|------:|--------------:|
| correct      |    15 |  7.6% |  4,360 chars  |
| wrong_boxed  |    28 | 14.1% |  8,637 chars  |
| no_boxed     |   155 | 78.3% | 17,224 chars  |

Of the 43/198 (21.7%) outputs that reach `\boxed{...}`, **15/43 = 34.9% are correct**.
78% of failures are doom-loops that exhaust the 7,680-token Kaggle budget without
ever emitting a final answer (literal example: "Could be 'cap inside inside capsge'.
Not. Maybe the phrase is 'cap inside inside capsge'. Could be ..." repeated for
thousands of tokens).

Implication: every CoT-bearing SFT variant fought the base model's prior and
destroyed it (JOB-003/004/005/006/007 all regressed). The minimal-supervision
answer-only LoRA (r=4) didn't fight the prior — it just slightly biased the model
toward emitting `</think>` then `\boxed{...}` earlier, leaving the σ-derivation
capability untouched.

**Iteration direction:** push the no_boxed → boxed conversion rate higher with
gentle compounding of minimal supervision. If in-boxed accuracy holds at ~35% and
boxed-rate climbs to 60%, expected accuracy ≈ 21%.

**Rank vs epochs trade-off (JOB-008/009/010, same corpus):**

| metric            | r=4 e=1 (JOB-008) | r=32 e=1 (JOB-009) | r=4 e=3 (JOB-010) |
|-------------------|-------------------|---------------------|--------------------|
| accuracy          | **7.58%**         | 5.56%               | 6.06%              |
| boxed_rate        | 21.7%             | 21.7%               | **28.3%**          |
| in_boxed_accuracy | **34.9%**         | 25.6%               | 21.4%              |

- Training pressure (rank OR epochs) trades termination-rate against in-boxed
  accuracy. Net acc = boxed_rate × in_boxed_acc is roughly flat.
- More rank → corrupts in_boxed content only (boxed_rate unchanged).
- More epochs → shifts more prompts to terminate, but ALSO corrupts in_boxed.
- The bivalued answer-only corpus carries both a termination signal (cheap)
  AND an answer-distribution signal (expensive, useless on held-out). r=4 e=1
  captures the first without much of the second; everything else trades off.

**SFT plateau confirmed at ~7-8%.** Corpus expansion to 6378 examples (JOB-012)
regressed to 4.55% — 4.6× more gradient steps deepened memorization. The step
count is the key variable, not corpus size. All SFT answer-only variants follow
the same monotone trade-off:

| steps | job | boxed_rate | in_boxed_acc | accuracy |
|---|---|---|---|---|
| 173 | JOB-008 | 21.7% | **34.9%** | **7.58%** |
| 519 | JOB-010 | 28.3% | 21.4% | 6.06% |
| 798 | JOB-012 | 33.8% | 13.4% | 4.55% |

Root cause: every answer-only training example couples (1) a termination signal
("emit \boxed{}") with (2) an answer-distribution signal ("this Wonderland phrase
is valid"). Signal (1) is useful; signal (2) is noise on held-out (different σ).
More steps memorize more of (2), corrupting in_boxed accuracy. Corpus diversity
does not help because the LABEL text is still the same 1576-phrase vocabulary.

**Next: JOB-013 (max_steps=173 on 6378-corpus, same step count as JOB-008 but
one pass through each diverse example).** If this also plateaus, SFT is done and
we pivot to Axis 5 (GRPO) with the existing verifier reward.

## SFT campaign summary (Axis 4)

| Job | Corpus | LoRA | Epochs | LR | Acc | Δ vs 5.05% |
|---|---|---|---|---|---|---|
| JOB-003 | 38 traces v1 | r=64 α=128 | 3 | 2e-4 | 4.04% | -1.01 |
| JOB-004 | 38 traces v1 | r=32 α=64 | 3 | 2e-4 | 5.05% | 0.00 |
| JOB-005 | 97 traces v1 (partial, 2/10ep) | r=32 α=64 | — | 2e-4 | 2.02% | -3.03 |
| JOB-006 | 1378 v1 (full) | r=32 α=64 | 3 | 2e-4 | 0.51% | -4.54 |
| JOB-007 | 1378 v2 (short CoT) | r=16 α=32 | 2 | 2e-4 | 1.52% | -3.53 |
| **JOB-008** | **1378 answer-only** | **r=4 α=8** | **1** | **1e-4** | **7.58%** | **+2.53** |
| JOB-009 | 1378 answer-only | r=32 α=64 | 1 | 1e-4 | 5.56% | +0.51 |
| JOB-010 | 1378 answer-only | r=4 α=8 | 3 | 1e-4 | 6.06% | +1.01 |
| JOB-012 | 6378 mixed (real+synth) | r=4 α=8 | 1 | 1e-4 | 4.55% | -0.50 |

## Queue

- `queue/pending/` — drafted, awaiting GPU allocation
- `queue/approved/` — running or ready to run
- `queue/done/` — completed (result in result section of manifest)
- `queue/rejected/` — with reason

## Eval

- `eval/held_out_real.csv` — 198 cipher problems from train.csv by id-hash
- `eval/score.py` — `\boxed{}` extraction + Wilson 95% CI scorer
- `eval/results/` — JSON predictions per run
- `eval/results/baseline_4b_held_out_real.json` — 10/198 baseline
- `eval/results/sft_4b_answeronly_r4e1.json` — 15/198 JOB-008

## Data

- `data/generator.py` — synthetic substitution-cipher generator (unused so far)
- `data/verifier.py` — deterministic decoder (rule-based reward; intended for Axis 5 GRPO)
- `data/derive_sigma.py` — extract σ from a real cipher problem's demos+answer
- `data/cot_writer.py` — v1 long deterministic CoT writer (~520 tok) — abandoned
- `data/cot_writer_v2.py` — v2 short focused CoT writer (~75 tok) — abandoned
- `data/build_determ_corpus.py` / `build_determ_corpus_v2.py` — build v1/v2 JSONL
- `data/build_synthetic_answer_only.py` — generate real-answer + fresh-σ synthetic examples
- `data/corpora/determ_train_cot.jsonl` — 1378 v1 traces
- `data/corpora/determ_train_cot_v2.jsonl` — 1378 v2 traces
- `data/corpora/answer_only.jsonl` — 1378 prompt → `\boxed{answer}` (winning corpus)
- `data/corpora/answer_only_synth5k.jsonl` — 5000 synthetic (real answers + fresh σ)
- `data/corpora/answer_only_mixed6k.jsonl` — 6378 combined (real + synth)

## Last updated

2026-05-15 — JOB-012 confirmed SFT plateau; step count is the key variable; pivot to GRPO next.
