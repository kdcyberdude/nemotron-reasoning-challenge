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
| 2 — Tokenization handling | **exhausted** | — | JOB-025: char-sep hurts (base 5.05%→3.03%, JOB-008 7.58%→1.01%); tokenization is not the bottleneck |
| 3 — Synthetic data generator | **exhausted** | — | JOB-023: 4.55%; JOB-024: 7.58% (ties JOB-008); diverse σ trades in_boxed_acc for boxed_rate at ~equal exchange; net stays at 7.5% |
| 4 — SFT mode | plateaued | answer-only r=4 7.58% | STaR SFT (JOB-018) matched ceiling at 7.58%; ceiling is teacher capability |
| 5 — RL GRPO | **dead** | — | All variants failed: Mamba-H doom-loops at T>0; reward_std=0 for JOB-017/019/020/021/022v3 |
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

**JOB-013 (max_steps=173 on 6378-corpus) confirmed: synthetic examples actively
suppress the real-problem termination signal.** boxed_rate collapsed from 21.7%
to 4% at the same step count. SFT is done.

**Axis 5 GRPO — dead (2026-05-16).** All GRPO variants failed. Root cause:
Nemotron-H (Mamba-H architecture) doom-loops at any T>0 due to SSM state
sensitivity. JOB-017 (answer-only warm-start), JOB-019 (cotv2closed, T=0.9),
JOB-020 (star_sft, HF generate), JOB-021 (vLLM wrong model), JOB-022v3 (vLLM
with merged model path fix) all showed reward_std=0 for 40+ consecutive steps.
Diagnostic at T=0.2 confirmed: model still doom-loops (repetitive patterns, no
\boxed{}) even with use_mamba_kernels=False. GRPO requires T>0 for exploration;
Mamba-H requires T=0 for coherence. Fundamental incompatibility.

**Pivot: Axis 3 Synthetic SFT.** Train on diverse σ mappings with RANDOM
English plaintexts (not Wonderland vocab). Hypothesis: diverse σ training improves
in_boxed_accuracy (when model terminates, it reasons correctly from σ). Previous
synth5k hurt because it used Wonderland answers = same answer distribution as
training; random answers break this memorization coupling.

**JOB-023 / JOB-024 result: Axis 3 exhausted.**

Three-way comparison reveals a conservation law: diverse σ training trades
in_boxed_acc for boxed_rate at approximately equal exchange. Net accuracy stays at
~7.5% regardless of vocab choice.

| | JOB-008 (real) | JOB-024 (wl-vocab synth) | JOB-023 (rand vocab) |
|---|---|---|---|
| boxed_rate | 21.7% | 24.7% | 37.4% |
| in_boxed_acc | **34.9%** | 30.6% | 10.8% |
| accuracy | **7.58%** | **7.58%** | 4.55% |

JOB-024 (Wonderland vocab + diverse σ) ties JOB-008 exactly at 15/198 = 7.58%.
The additional 6 terminations are all wrong_boxed — the model commits on 6 more
problems but can't actually solve them.

**Root cause**: the ~35% in_boxed_acc ceiling is the model's actual σ-derivation
capability. Diverse σ training makes the model terminate more, but doesn't improve
per-termination reasoning quality. More/different SFT cannot break this ceiling.

**JOB-025 result: Axis 2 exhausted.** Char-separated format (spaces between each
cipher letter) was tested on both the base model and JOB-008 adapter.

| | base (word-level) | base (char-sep) | JOB-008 (word-level) | JOB-008 (char-sep) |
|---|---|---|---|---|
| accuracy | 5.05% | 3.03% | 7.58% | **1.01%** |
| boxed_rate | 21.7% | 31.8% | 21.7% | 35.4% |
| in_boxed_acc | 23.3% | 9.5% | 34.9% | **2.9%** |

Char-sep triggers the same conservation-law pattern as diverse-σ training: boxed_rate
increases (model terminates more) while in_boxed_acc collapses (answers become wrong).
The exchange is far worse than break-even. For the JOB-008 adapter the collapse is
catastrophic (34.9% → 2.9%) because the adapter is trained on word-level prompts and
char-sep is out-of-distribution.

**Root cause confirmed**: tokenization is NOT the bottleneck. The model tracks letter
substitutions adequately within the existing tokenization. The ~35% in_boxed_acc ceiling
is the model's actual σ-derivation capability regardless of input format.

**Remaining axes**: Axis 6 (internal verification CoT) and Axis 7 (distillation
teacher) are API-budget dependent. Inference-time tricks (logit bias for \boxed{}
termination, multi-pass generation) remain unexplored.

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
| JOB-013 | 6378 mixed, max_steps=173 | r=4 α=8 | — | 1e-4 | 1.52% | -3.53 |
| JOB-018 | 90 STaR traces (JOB-008 T=0.0 correct) | r=4 α=8 | 3 | 1e-4 | **7.58%** | +2.53 |

## Axis 3 synthetic SFT campaign

| Job | Corpus | Vocab | boxed_rate | in_boxed_acc | Acc | Notes |
|---|---|---|---|---|---|---|
| JOB-023 | 1378 random-plaintext synth | ~300 generic English words | 37.4% | 10.8% | 4.55% | Regression; diverse σ helped boxed_rate but wrong vocab |
| JOB-024 | 1378 Wonderland-vocab synth | 77 Wonderland words (exact match) | 24.7% | 30.6% | 7.58% | Ties JOB-008; diverse σ trades boxed_rate for in_boxed_acc, net conserved |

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
- `data/corpora/star_corpus.jsonl` — 90 STaR traces: JOB-008 T=0.0 correct CoT outputs (for SFT)
- `data/corpora/solvable_only.jsonl` — 90 solvable prompts: subset of answer_only where JOB-008 correct (for GRPO; GRPO now dead)
- `data/build_random_synth.py` — Axis 3: generates random-plaintext synthetic cipher SFT corpus (diverse σ, non-Wonderland answers)
- `data/corpora/answer_only_random_synth.jsonl` — 1378 synthetic problems with random English answers + fresh σ (Axis 3, JOB-023)
- `data/build_wonderland_synth.py` — Axis 3 v2: generates Wonderland-vocab synthetic corpus (77-word vocab + fresh diverse σ)
- `data/corpora/answer_only_wonderland_synth.jsonl` — 1378 synthetic problems with Wonderland vocab + fresh σ (Axis 3, JOB-024)

## Axis 2 tokenization campaign

| Job | Format | Model | boxed_rate | in_boxed_acc | Acc | Notes |
|---|---|---|---|---|---|---|
| JOB-025A | char-sep | base (no adapter) | 31.8% | 9.5% | 3.03% | Regression vs 5.05% baseline |
| JOB-025B | char-sep | JOB-008 adapter | 35.4% | 2.9% | 1.01% | Catastrophic regression vs 7.58% |

## Last updated

2026-05-16 — Axis 2 exhausted. JOB-025: char-sep format hurts both base (5.05%→3.03%) and JOB-008 adapter (7.58%→1.01%). Char-sep produces the same conservation-law pattern as diverse-σ SFT: boxed_rate up, in_boxed_acc collapse, net far worse than break-even. Tokenization is not the bottleneck. Axes 2, 3, 4, 5 all exhausted. Remaining: Axis 6 (internal verification CoT) and Axis 7 (distillation teacher), both API-budget dependent.

## Self-consistency (sc-n8) results — 2026-05-16

T=0.7 n=8 max_tokens=7680 on held_out_real (198 problems):

| Model | Greedy | sc-n8 | sc-n8 lift | Notes |
|---|---|---|---|---|
| Base 4B no-adapter | 10/198 = 5.05% | 22/198 = 11.11% | +6.06pp | Current best. Wilson lower: 7.45% |
| JOB-008 (r=4 α=8 AO) | 15/198 = 7.58% | 19/198 = 9.60% | +2.02pp | SFT reduces diversity, hurts sc-n8 |
| Star-r4-e3 | 9/198 = 4.55% | pending (GPU 3) | — | Star adapter sc-n8 in progress |

**Key finding**: Base model sc-n8 (11.11%) > JOB-008 sc-n8 (9.60%). SFT training pushes model toward one mode, reducing diversity → less sc-n8 benefit. The best Kaggle-submission strategy for cipher is base model + sc-n8 (if inference budget allows).

## JOB-020 GRPO — KILLED 2026-05-16

- Steps 1-2: reward=0.025, reward_std=0.04629 — FIRST non-zero cipher GRPO reward ever
- Step 3: reward=0, reward_std=0, frac_reward_zero_std=1 — complete collapse
- Mechanism: steps 1-2 gradient taught model to terminate quickly; step 3 all outputs terminate with wrong answers (reward=0 everywhere); no variance → no gradient forever
- Run killed at step 3. All axes exhausted. Cipher is capped at ~11% with available methods.

## Last updated

2026-05-16 — ALL AXES EXHAUSTED (1-5, 5b sc-n8). Best greedy: 7.58% (JOB-008). Best overall: 11.11% (base sc-n8 T=0.7). GRPO dead at step 3 (degenerate absorbing state). Remaining: Axis 6/7 (API distillation), not planned yet.
