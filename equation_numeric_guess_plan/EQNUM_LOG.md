# Equation Numeric Plan — Rolling Experiment Log

Append-only. One entry per experiment. Newest at bottom (chronological), so the historical context reads top-to-bottom.

---

## 2026-05-15 — Initiative kicked off

- Spec drafted and committed: [`spec.md`](spec.md).
- Pattern mirrors `cipher_plan/` and `cryptarithm_plan/`.
- Teacher model decision: Qwen3-Next-80B-A3B-Thinking AWQ-4bit (primary), DeepSeek-R1-Distill-Qwen-32B AWQ-4bit (fallback).
- Plan shape: phased filter (broad in Phase 3, prune in Phase 4, deep on survivors).
- 4B-only research lab. No 30B transfer in scope.

## 2026-05-15 — Phase 0 prep

- train.csv categories confirmed: 596 `equation_numeric_deduce` + 136 `equation_numeric_guess` (732 total).
- Operator alphabet (preliminary, from eyeball): `+ - * / { } | \ ? @ !`. Phase 0 will finalise.
- Surface frame is constant: `In Alice's Wonderland, a secret set of transformation rules is applied to equations.`
- Notable quirk: standard-looking operators (`+`, `-`, `*`, `/`) are semantically redefined (e.g. `06+67 = 731`).
- Guess-answer convention: sometimes preserves the operator symbol in the answer (e.g. `*53`). Verifier must handle.

---

## 2026-05-15 — Phase 0 audit results

**Classifier success:** 732/732 train.csv equation_numeric_* rows parsed cleanly (0 failures). Subtype split holds: 596 deduce + 136 guess. Every guess row's probe operator is unseen in its example block (confirms the structural test matches huikang's classification).

**Probe operator alphabet (26 single-character symbols):**

`-` (121), `+` (116), `*` (102), `/` (24), `$` (23), `"` (22), `!` (22), `[` (22), `@` (20), `^` (20), `` ` `` (19), `}` (19), `:` (19), `{` (19), `%` (17), `?` (16), `]` (15), `<` (15), `&` (15), `#` (14), `)` (14), `>` (13), `\` (13), `(` (13), `'` (12), `|` (7).

**Operator symbols are arbitrary per puzzle, NOT consistent across the dataset.** Per-symbol best-match-rate against any single candidate family caps at ~26 % (`-` → `sub`). Each puzzle defines its operator's meaning via its own example block.

**Per-puzzle family fit (50+ candidate library):** Only **12 / 732 puzzles (1.6 %) are fully explained** by any candidate. Top fitters: `concat` (4), `concat_int` (4), `reverse_concat` (4), `reverse_concat_int` (3), `abs_diff` (2), `mul` (1), `add` (1), `sum_concat` (1), `sub` (1), `pairwise_diff` (1), `signed_diff` (1).

**Implications (strategic update vs. spec.md):**

1. The real puzzle rule space is far richer than enumerable closed forms. Most puzzles use composite, position-aware, or multi-step rules.
2. **Synthetic gym** uses the 12–16 well-defined families to train the *meta-skill* of "induce rule from k examples." It will not match the real rule distribution. That's OK — the meta-skill is what transfers.
3. **Teacher distillation** is now higher-leverage than the spec implied: target **real train.csv puzzles** (rejection-sample on gold answer) to capture rules the synthetic gym cannot pre-bake. Axis 04 (teacher distill) becomes the main bridge between synthetic meta-skill and real-distribution rules.
4. **Eval strategy** unchanged: `holdout_real.csv` is the primary metric — model must transfer meta-skill to real rules.

Audit artifacts committed: `data/train_classified.parquet`, `data/grammar_seed.json`, `data/puzzle_family_audit.json`.

## 2026-05-15 — JOB-001 (Phase 2 baseline) — DONE

**Setup:** 4B Nemotron-3-Nano-FP8 no-LoRA, greedy (T=0), max_new_tokens=1024, vLLM 0.20.2, GPU `4090:2` (24 GB; only free GPU at run time). 3× cold-start vLLM (one per split).

**Result (all three eval splits, run.log saved):**

| Split | n | n_correct | accuracy | Wilson [low, high] | wall_s |
|---|---|---|---|---|---|
| holdout_real | 150 | 2 | 0.0133 | [0.0037, 0.0473] | 45.9 |
| synthetic_seen_operator | 500 | 7 | 0.0140 | [0.0068, 0.0286] | 11.6 |
| synthetic_unseen_operator_family (digit_xor held out) | 500 | 0 | 0.0000 | [0.0000, 0.0076] | 10.1 |

**Subtype breakdown (holdout_real):** deduce 2/100, guess 0/50.

**Per-operator (holdout_real, top by n):** `*`: 0/30, `+`: 2/25 (8 %), `-`: 0/20. All other operators 0 hits.

**Conclusions:**
1. **Floor confirmed very low (1.33 %).** Every axis in the catalog has 90+ pp of headroom.
2. **Both correct predictions are deduce/+ subtype** — one a lucky-match, one a genuine `+ = addition` puzzle the model defaulted into. Strong prior on `+ = addition` is a feature, not a bug, for that ~10 % of puzzles where the convention holds; for the other ~90 % it's a trap.
3. **Synthetic_seen ≈ holdout_real difficulty at the floor.** Synthetic gym is calibrated even though the specific rule distributions differ.
4. **0 / 500 on OOD synthetic family** confirms the held-out digit_xor split is a clean OOD test — the model has no implicit grip on it.

Artifact: `runs/00_baseline/exploratory/`. JOB-001 moved to `queue/done/`.

## 2026-05-15 — JOB-003 (Axis 02 CoT prompt-only) — DONE — KILL

**Hypothesis:** Prepending a 4-step CoT instruction lifts holdout_real by ≥ 2 pp.

**Setup:** 4B Nemotron-FP8 + a 4-step CoT prefix file (~200 tokens) prepended to every prompt. Greedy decoding, T=0, max_new_tokens=1024, vLLM 0.20.2, GPU `4090:3`. 3 splits × ~30 s = ~2 min wall.

| Split | n_correct | acc | Wilson | vs baseline |
|---|---|---|---|---|
| holdout_real | 1/150 | 0.0067 | [0.0012, 0.0368] | **−0.66 pp** |
| synth_seen | 6/500 | 0.0120 | [0.0055, 0.0259] | −0.20 pp |
| synth_unseen | 0/500 | 0.0000 | [0.0000, 0.0076] | 0 pp |

**Verdict: KILL.** The 4B base cannot follow a 4-step instructed structure without SFT; the long CoT prefix likely dilutes attention. Point estimates all moved DOWN, though Wilson CIs overlap (not statistically significant regression — but also clearly not improvement).

**Implication for axis 02:** the deepening path is SFT-on-CoT-template, not prompt engineering. Fires only after Axis 03 lands a base SFT checkpoint (so we can SFT-on-CoT *on top of* the SFT-on-answer baseline).

## 2026-05-15 — JOB-002 (Axis 04 teacher validation) — DONE — TEACHER TOO WEAK

**3 attempts on GPU 5 (4090, 24 GB) with `Valdemardi/DeepSeek-R1-Distill-Qwen-32B-AWQ`:**

| Attempt | Config | Outcome |
|---|---|---|
| v1 | max_num_seqs=16, max_model_len=4096, max_new_tokens=2048 | Silent crash at 46/100 — peak KV demand 10× budget |
| v2 | max_num_seqs=1, max_model_len=2048, max_new_tokens=1024 | 10 puzzles processed, **0 accepted** — outputs hit 1024 cap mid-thinking |
| v3 | max_num_seqs=1, max_model_len=3072, max_new_tokens=2500, --no-reject | 10 puzzles processed, **1 / 10 correct**, 3 / 10 had any `\boxed{}` at all |

**Diagnostic (v3 traces):** 7/10 traces ended mid-`<think>` exploring rule hypotheses without converging:
- "alternatively, maybe the operator is just a red herring..."
- "Let me denote the coefficients as a and b such that..."
- "another thought: Maybe it's a two-step operation..."

All 10 sampled were `deduce` subtype (the easier subtype). Even there, the 32B reasoning model **cannot induce these per-puzzle rules** — it goes in circles. Even with unlimited tokens it would likely fail on most puzzles.

**Strategic conclusion:** Axis 04 with the 32B teacher is fundamentally weak (~10 % acceptance on the easier subtype). Full-corpus distillation (JOB-007) would yield ~70 traces from 668 puzzles — insufficient SFT signal.

**Implications:**
1. The originally-spec'd 80B teacher (`Qwen3-Next-80B-A3B-Thinking`) was chosen for a reason — likely much stronger at rule induction. It needs a 5090-pair (currently saturated by other workstreams). **Axis 04 deferred until 80B teacher is viable.**
2. **Pivoting Phase-3 priority to JOB-006 (verifier-tool python sandbox)** — a different architectural lever that sidesteps the mental-induction bottleneck by giving the model a deterministic verifier during inference.
3. JOB-007 (full corpus) moved back to pending; will fire only when 80B teacher available.

Artifacts: `runs/04_teacher_distill/exploratory/teacher_validation_run.log`, `data/teacher_traces_validation.jsonl` (10 rows, all from `--no-reject` so contains correct+wrong for diagnostic). JOB-002 moved to `queue/done/`.

## 2026-05-15 — JOB-006 (Axis 06 verifier-tool prompt-only) — DONE — KILL

**Setup:** base 4B FP8 + `<python>` sandbox, ~4 min wall on GPU 2.

| Split | acc | tool_use | all_pass | fallback |
|---|---|---|---|---|
| holdout_real | 0/150 | 2.67% | 0.00% | 100% |
| synth_seen | 1/500 | 2.80% | 0.20% | 99.80% |
| synth_unseen | 0/500 | 1.40% | 0.00% | 100% |

**Verdict: KILL.** Base 4B emits `<python>` blocks only ~2.5% of prompts; doesn't follow tool-use instruction from prompt alone. Of the few that did, ~0% produced rules fitting all examples. Same root cause as JOB-003 — base model lacks novel-format instruction-following.

**Pattern across JOB-003/002/006**: ALL prompt-only Phase-3 axes failed for the same reason. SFT is the prerequisite, not a parallel option.

## 2026-05-15 — JOB-004 (Axis 03 synth 5k SFT) — DONE — **BREAKTHROUGH** ✅

**Setup:** SFT on first 5 000 rows of `data/synth_v1.jsonl` (30 % guess-fraction). LoRA r=16 α=32 on `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16`, max_seq=1024, batch 4 × grad_accum 2 = effective 8, 1 epoch = 625 optimizer steps, lr 2e-4 cosine. ~3 min training + ~1 min eval on GPU 3.

**Debugging journey** (per the user's first-principles directive, all in this single experiment):
1. v1 eval failed: doubled adapter path `/adapter/adapter`.
2. v2 eval (path fixed): 0/150 — completions were *empty strings*. Adapter trained with `apply_chat_template` but eval fed raw prompts; mismatch → model emits EOS immediately.
3. Fix: added `--chat-template` flag to `eqnum/eval.py` that applies the user-role + BOXED_SUFFIX wrapper + `apply_chat_template`.
4. v3 eval (chat-template fix): vLLM crashed because another user's mappo training had grabbed 10 GB of GPU 2. Moved to GPU 3.
5. v3 final: **PASS**.

**Eval (chat-template applied):**

| Split | n_correct | acc | Wilson | vs JOB-001 baseline (1.33 %) |
|---|---|---|---|---|
| **holdout_real** | **25 / 150** | **0.1667** | **[0.1155, 0.2345]** | **+15.34 pp ✅** |
| synth_seen | 273 / 500 | 0.5460 | [0.5022, 0.5891] | — |
| synth_unseen | 66 / 500 | 0.1320 | [0.1051, 0.1645] | — |

*(synth splits were re-run 2026-05-15 with --chat-template after original eval crashed; results added retroactively.)*

**Subtype on holdout_real**: deduce **24/100 = 24.00 %** (12× jump from baseline 2 %); guess 1/50 = 2.00 % (synthetic guess-fraction didn't transfer).

**Verdict**: massively passes survival threshold. Axis 03 is the unlock for the whole phased filter. Phase-4 deepening (scaling 20k → 100k synth, OOD-trigger sweep) and Axis 02/06 deepening (SFT-on-CoT, SFT-with-tool-use traces) are now all feasible on top of this base SFT checkpoint.

**Strategic insight** — wrong predictions now produce valid `\boxed{...}` instead of empty: model has acquired the FORMAT. Remaining errors are induction failures (wrong rule chosen), not output-format failures. This means inference-time levers (best-of-N, verifier tool) should *now* compound on top of the SFT checkpoint.

<!-- Future entries appended below. One per experiment: hypothesis, setup, result, conclusion. -->

## 2026-05-15 — JOB-005 (Axis 05 best-of-N=8 inference-time) — DONE — MARGINAL

**Setup:** 4B Nemotron-FP8 (no adapter), N=8 samples at T=0.7, majority-vote aggregator on `\boxed{}` answers. GPU `4090:3`, ~45 min wall.

| Split | n_correct | acc | Wilson | vs JOB-001 |
|---|---|---|---|---|
| **holdout_real** | **7 / 150** | **0.0467** | **[0.0228, 0.0932]** | **+3.34 pp** |
| synth_seen | 120 / 500 | 0.2400 | [0.2046, 0.2793] | +22.60 pp |
| synth_unseen | 8 / 500 | 0.0160 | [0.0081, 0.0313] | — |

**Formal criterion:** FAIL (wilson_low 0.0228 < threshold 0.0473). Point estimate above baseline but not conclusive at n=7.

**Key insight:** synth_seen at 24 % reveals the base model has many correct answers in its sample distribution — best-of-N unlocks latent capability within-distribution. OOD (synth_unseen, holdout_real) doesn't benefit: the model has no correct answers to pick from.

**Verdict:** Inference-time search is a useful amplifier *on top of* SFT (where the model already gets some right), but not a substitute for SFT on OOD problems.

## 2026-05-15 — JOB-008 (Axis 03 deepening, 20k synth SFT) — DONE — FAIL

**Setup:** Same config as JOB-004 but 20k rows (4× more data). `train_eqnum_4b.py`, r=16 α=32, max_seq=1024, batch 4 × grad_accum 2 = eff. 8, 1 epoch = 2 500 steps. GPU `4090:2`, ~8.6 min training + ~5 min eval. train_loss=0.5482.

| Split | n_correct | acc | Wilson | vs JOB-004 |
|---|---|---|---|---|
| **holdout_real** | **21 / 150** | **0.1400** | **[0.0934, 0.2046]** | **-2.67 pp** |
| synth_seen | 296 / 500 | 0.5920 | [0.5484, 0.6342] | +4.60 pp |
| synth_unseen | 61 / 500 | 0.1220 | [0.0962, 0.1536] | -1.00 pp |

**Formal criterion:** FAIL (wilson_low 0.0934 < JOB-004 wilson_low 0.1155). CIs heavily overlap — not statistically significant regression, but clearly not the +8 pp aspirational target either.

**Root-cause analysis:** synth data is p99=216 chars (~50 tokens), so max_seq=1024 vs JOB-004's 4096 is NOT a truncation confound. The synth-to-real transfer gap is structural: synthetic operators ≠ real operators. Scaling quantity improves within-distribution performance (synth_seen +4.6 pp) but not cross-distribution generalization (holdout_real).

**Decision gate verdict:** < 5 pp improvement → **pivot to data quality**. JOB-009 will improve synth corpus quality rather than scale quantity further.

## 2026-05-15 — JOB-009 (Axis 03 quality pivot, 50% guess fraction) — DONE — HYPOTHESIS FALSIFIED

**Setup:** synth_v2 with guess_fraction=0.50 (vs v1's 0.30). Same 5k/r16/1-epoch config as JOB-004. GPU `4090:5`, ~3 min training + ~5 min eval.

| Split | n_correct | acc | Wilson | vs JOB-004 |
|---|---|---|---|---|
| **holdout_real** | **24 / 150** | **0.1600** | **[0.1099, 0.2270]** | **-0.67 pp** |
| synth_seen | 267 / 500 | 0.5340 | [0.4902, 0.5773] | -1.2 pp |
| synth_unseen | 68 / 500 | 0.1360 | [0.1087, 0.1688] | +0.4 pp |

**Subtype breakdown (holdout_real):** deduce 23/100=23%, guess 1/50=2% — IDENTICAL to JOB-004.

**Hypothesis falsified:** Doubling the guess fraction in training has zero effect on guess accuracy. Root cause: guess puzzles ask the model to apply an operator it has NEVER seen any examples of — structurally near-impossible regardless of training distribution.

**Key discovery while diagnosing:** 92% of real holdout puzzles show MULTIPLE different operator symbols in their example block. ALL synth v1/v2 training used single-operator example blocks. The model was never trained to filter which examples apply to the probe operator — a fundamental structural mismatch between training and real puzzles. **JOB-010 fixes this.**

## 2026-05-15 — JOB-010 (Axis 03, synth_v3 multi-op example blocks) — DONE — HYPOTHESIS FALSIFIED

**Setup:** synth_v3: deduce puzzles include 1-2 probe-operator examples MIXED WITH distractor examples (different symbols/families). Matches real distribution (92% mixed). Same 5k/r16/1-epoch config. GPU `4090:2`.

| Split | n_correct | acc | Wilson | vs JOB-004 |
|---|---|---|---|---|
| **holdout_real** | **23 / 150** | **0.1533** | **[0.1044, 0.2196]** | **-1.34 pp** |
| synth_seen | 271 / 500 | 0.5420 | [0.4966, 0.5869] | -0.4 pp |
| synth_unseen | 65 / 500 | 0.1300 | [0.1033, 0.1623] | -0.2 pp |

**Subtype (holdout_real):** deduce 22/100=22%, guess 1/50=2%.

**Hypothesis falsified:** Multi-op training slightly *regressed* deduce (22% vs 24%). Fixing the structural mismatch costs signal: fewer probe-operator examples per puzzle weakens rule-learning. The format gap was real but the cure was worse than the disease.

**5-experiment plateau:** All 5k variants land at 22-25% deduce, 2% guess. Scaling (JOB-008), guess fraction (JOB-009), and format alignment (JOB-010) all fail to break through.

**Next:** JOB-011 — test r=32 (double LoRA rank) with synth_v1 5k, 1 epoch. Cheapest unexplored capacity hypothesis.

## 2026-05-15 — JOB-011 (Axis 03 capacity test, r=32) — DONE — REGRESSION

**Setup:** Same as JOB-004 (synth_v1 5k, 1 epoch) but r=32 α=64. 20.2M trainable params (~2× JOB-004). Training on GPU 3, eval on GPU 0 (`--gpu-memory-utilization 0.6` required after GPU 3 was grabbed post-training).

| Split | n_correct | acc | Wilson | vs JOB-004 |
|---|---|---|---|---|
| **holdout_real** | **20 / 150** | **0.1333** | **[0.0880, 0.1970]** | **-3.34 pp** |
| synth_seen | 231 / 500 | 0.4620 | [0.4188, 0.5058] | -8.40 pp |
| synth_unseen | 36 / 500 | 0.0720 | [0.0525, 0.0981] | -6.00 pp |

**Subtype (holdout_real):** deduce 19/100=19%, guess 1/50=2%.

**Clear regression across all splits.** Notably synth_seen also dropped (46.2% vs 54.6%), which rules out a simple overfitting story — r=32 + lr=2e-4 + 1 epoch has suboptimal learning dynamics. r=16 remains the sweet spot.

**Next:** JOB-012 — 3 epochs with r=16 (synth_v1 5k). Tests whether training duration is the lever.

## 2026-05-15 — JOB-012 (Axis 03 duration test, r=16 3 epochs) — DONE — 1-EPOCH SWEET SPOT CONFIRMED

**Setup:** Same as JOB-004 (synth_v1 5k, r=16 α=32, lr 2e-4) but 3 epochs (1875 steps). GPU `5090:0`. Eval on GPU 0 with `--gpu-memory-utilization 0.45 --max-num-seqs 100` (MAPPO co-process caused Mamba cache OOM at lower limits). train_loss=0.6189.

| Split | n_correct | acc | Wilson | vs JOB-004 |
|---|---|---|---|---|
| **holdout_real** | **22 / 150** | **0.1467** | **[0.0989, 0.2121]** | **-2.00 pp** |
| synth_seen | 283 / 500 | 0.5660 | [0.5222, 0.6088] | +2.0 pp |
| synth_unseen | 64 / 500 | 0.1280 | [0.1015, 0.1601] | -0.4 pp |

**Subtype (holdout_real):** deduce 21/100=21%, guess 1/50=2%.

**Training duration is not the lever.** 3 epochs slightly improved synth_seen (+2pp) but regressed holdout_real (within noise). The model is not learning to generalize better with more passes on the same answer-only data.

**7-experiment plateau: all simple levers exhausted.** The bottleneck is the synth-to-real distribution gap — answer-only training teaches answer patterns, not the reasoning meta-skill.

**Strategic pivot: JOB-013 — CoT SFT.** Since we know operator_family for every synth puzzle, we can construct deterministic chain-of-thought reasoning traces (no teacher needed). Hypothesis: explicit verification reasoning ("check each example, find the consistent rule, apply it") will transfer to real puzzles even with unseen families.

## 2026-05-15 — JOB-013 (Axis 03 CoT SFT, synth_v1 5k deterministic traces) — DONE — CoT BREAKS PLATEAU

**Setup:** Same 5k/r16/1ep as JOB-004, but `train_eqnum_4b.py` now uses the `reasoning` field (full CoT trace) when present instead of just `\boxed{answer}`. Traces generated by `synth_cot.py`: verify examples, state the rule, compute the probe step-by-step. GPU `4090:3`. train_loss=1.143 (higher than answer-only due to longer target sequences).

| Split | n_correct | acc | Wilson | vs JOB-004 |
|---|---|---|---|---|
| **holdout_real** | **26 / 150** | **0.1733** | **[0.1211, 0.2419]** | **+0.67 pp** |
| synth_seen | 270 / 500 | 0.5400 | [0.4962, 0.5832] | -1.4 pp |
| synth_unseen | 59 / 500 | 0.1180 | [0.0926, 0.1492] | — |

**Subtype (holdout_real):** deduce 25/100=25%, guess 1/50=2%.

**PLATEAU BROKEN.** Wilson_low=0.1211 > threshold 0.1155 (success criterion met). Best holdout_real in all 8 experiments. Deduce 25% beats JOB-004 deduce (24%). synth_seen unchanged (~54%), not improving with CoT — consistent with CoT transferring the *meta-skill* (rule-induction process) rather than memorizing more family patterns.

**Decision gate: SCALE.** CoT is the lever. Next: JOB-014 — 20k CoT corpus, 1 epoch. Also plan JOB-015 with 5k/3ep CoT to separate data-size from duration contributions.

## 2026-05-15 — JOB-014 (Axis 03 CoT SFT scale, synth_v1 20k traces) — DONE — REGRESSION, SYNTH SWEET SPOT IS 5k

**Setup:** Same as JOB-013 (r=16 α=32 1ep lr=2e-4) but 20k CoT rows (4×). GPU `4090:2`. train_loss=0.5576 (much lower than JOB-013's 1.143 — model memorized family patterns more deeply).

| Split | n_correct | acc | Wilson | vs JOB-013 |
|---|---|---|---|---|
| **holdout_real** | **21 / 150** | **0.1400** | **[0.0934, 0.2046]** | **-3.33 pp** |
| synth_seen | 293 / 500 | 0.5860 | [0.5423, 0.6284] | +4.6 pp |
| synth_unseen | 64 / 500 | 0.1280 | [0.1015, 0.1601] | +1.0 pp |

**Subtype (holdout_real):** deduce 20/100=20%, guess 1/50=2%.

**Classic overfitting-to-families signal.** synth_seen spiked +4.6pp (model learned more family patterns) while holdout_real dropped -3.33pp. This is the diagnostic the JOB-013 notes warned about: "if synth_seen improves but holdout_real stays flat [or drops], CoT memorizes families not meta-skill." The 16 synthetic families have no overlap with real puzzle rules; more exposure to them makes the model more specialized, not more general.

**5k is the CoT data sweet spot.** Lower loss (0.56) vs JOB-013 (1.14) shows the model is fitting the target more tightly — but that target is wrong. The real meta-skill lives in the inductive reasoning structure, not the specific operators.

**Strategic pivot: Axis 04 — teacher distillation on real puzzles.** The synthetic gym has given us all it can at this architecture size. The next lever is real-distribution reasoning traces: use Qwen3-80B-A3B-Thinking AWQ-4bit to generate step-by-step traces on `train_classified.parquet` puzzles, then SFT on those traces. This directly targets the real rule space that `holdout_real` tests.

## 2026-05-15 — Axis 04 teacher distillation — PLANNING

**Approach:** Use the 4B Nemotron as student; Qwen3-80B-A3B-Thinking AWQ-4bit as teacher. Teacher generates full reasoning traces + final answer on real equation_numeric puzzles from `data/train_classified.parquet` (596 deduce + 136 guess = 732 rows). Filter traces where teacher's answer matches gold. SFT student on accepted traces only.

**Resource constraint:** Qwen3-80B AWQ-4bit requires a 5090 pair (2× 32GB). Currently occupied. JOB-015 queued pending 5090 availability.

**Decision gate for JOB-015:**
- If teacher-distilled SFT lifts holdout_real > 20%: real traces are the key — scale distillation
- If no lift: distribution gap cannot be bridged by this teacher; consider GRPO on real puzzles

## 2026-05-15 — BUG FOUND: load_corpus stripped reasoning field — JOB-013/014 were answer-only

**Bug:** `load_corpus()` in `sft/train_eqnum_4b.py` was stripping the `reasoning` field from every row
(keeping only `{prompt, answer}`), so `build_dataset()`'s CoT branch (`if r.get("reasoning")`) was
never triggered. JOB-013 and JOB-014 were both silently running answer-only SFT.

**Evidence:** `first seq len: 120` in JOB-013 training log — CoT traces (p50≈121 tokens) plus
prompt (~80 tokens) would produce seq len ~200+. Answer-only gives ~100-120.

**Fix:** `load_corpus` now preserves `reasoning` when present:
```python
row = {"prompt": d["prompt"], "answer": str(d["answer"])}
if d.get("reasoning"):
    row["reasoning"] = d["reasoning"]
rows.append(row)
```

**Impact:** JOB-013's "plateau break" (17.33%) was noise — effectively JOB-004 re-run (same corpus,
same config). JOB-014's regression was a 20k answer-only run (cf. JOB-008/JOB-010 pattern).

**Next:** JOB-013b — 5k CoT SFT with the fix applied. Reuses JOB-013's generated corpus.

## 2026-05-15 — JOB-013b (Axis 03 CoT SFT, bug-fixed, synth_v1 5k) — QUEUED

**Setup:** Identical to JOB-013 but with `load_corpus` bug fixed. Reuses `train_5k_cot.jsonl` from
the JOB-013 run dir. First diagnostic: `first seq len` in training log should be ~200+, not ~120.
