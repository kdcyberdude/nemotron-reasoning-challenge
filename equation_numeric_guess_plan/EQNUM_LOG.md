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

<!-- Future entries appended below. One per experiment: hypothesis, setup, result, conclusion. -->
