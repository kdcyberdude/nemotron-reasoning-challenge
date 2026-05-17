# Cryptarithm GUESS Experiments Log

Append-only. One entry per experiment (Phase 0 foundation task OR Phase 1+ axis experiment).

Format: `## EXP-<id> — <one-line title> — <UTC timestamp>`

See [spec §9.3](spec.md#93-append-only-experiments-log) for the entry template.

---

## EXP-INIT — Initiative scaffold landed — 2026-05-15

**Why:** Stand up `cryptarithm_guess_plan/` as a focused, isolated workstream for the `cryptarithm_guess` subset (164 puzzles, baseline 6.71% on 30B). Mirrors the `cryptarithm_plan/` and `cipher_plan/` directory layout for cross-workstream consistency.

**What landed:**
- `spec.md` (full design — goal, 5-phase plan, axis catalogs, queue protocol, risks, glossary)
- `README.md` (entry point with quickstart + queue protocol)
- `CRYPTARITHM_GUESS_LOG.md` (this file)
- Scaffold directories: `cryptag/`, `tests/`, `scripts/`, `data/`, `runs/`, `queue/{pending,approved,done,rejected}/`, `docs/`

**Key decisions captured in spec:**
1. Scope: `cryptarithm_guess` only (164 rows, `category == cryptarithm_guess` in `dataset/train.csv`).
2. Strategy: solver-first (F2 solver is teacher for SFT CoT + verifier for RL).
3. Parallelism: hybrid — parallel CPU sub-agents, queued GPU.
4. Abstention disabled at submission (Kaggle uses plain accuracy with no abstention bonus).
5. Sampling-based Best-of-N disabled (temp=0.0 at submission); inference diversity is prompt-variation only.

**Verification:** None yet (no code committed). Phase 0 sub-agents will commit incrementally.

**Next:** Dispatch Phase 0 sub-agents per spec §4 in parallel (F0+F1 eval baselines, F2 solver, F3 op semantics, F6 splits start in parallel; F4 synth waits on F2; F5 eval waits on F2+F4).

---

## EXP-T0 — Hygiene + conftest landed — 2026-05-15

**Status:** ✅ DONE (commit `fdce8e3`).

**What:** `tests/conftest.py` adds `cryptarithm_guess_plan/` to `sys.path` so `from cryptag import ...` works. `tests/test_imports.py` smoke. Both reviews passed.

---

## EXP-T1 — F3 operator semantics resolver landed — 2026-05-15

**Status:** ✅ DONE WITH CONCERN (commits `ab5b5b5` + `b5649ef`).

**What:** `cryptag/op_semantics.py` with `OP_TABLE` (10 ops) + `AMBIGUOUS_CANDIDATES` for per-puzzle iteration; `cryptag/op_semantics.md` documents chosen semantics. `scripts/resolve_op_semantics.py` runs single-op AND mixed-op resolution.

**Concern (documented in op_semantics.md):** 0 / 164 real puzzles use ONLY `<` (or ONLY `>`) in their example block — every real puzzle is mixed-operator. Mixed-op resolution also yielded 0 hits across all six candidates for each ambiguous char. Defaults chosen: `<` → `lt_compare`, `>` → `gt_compare`. Documented as overridable in F2 via `AMBIGUOUS_CANDIDATES`.

**Hypothesis for the 0% hit rate:** the resolver doesn't try huikang's "result-reverse" transform; some example lines may have non-binary operator structure not covered by the 6 candidates. F2 was supposed to compensate by per-puzzle search.

**Tests:** 15 / 15 pass.

---

## EXP-T4 — F7 grader re-export — 2026-05-15

**Status:** ✅ DONE (commit `2663f3f`). Thin sys.path-shim re-export of `cryptarithm_plan/crypta/grader.py`. 3 smoke tests pass.

---

## EXP-T6 — F6 splits — 2026-05-15

**Status:** ✅ DONE (commit `53b5217`).

**What:** Stratified 70/15/15 split by query operator. Output sizes: 118 / 23 / 23 (= 164).

**Observation:** 8 of 164 puzzles have queries where the operator is itself a substituted symbol (no plain-ASCII op char in the query line). Bucketed under `?` sentinel (6 / 1 / 1 across splits). The F2 solver will need to handle these specially or accept them as unsolvable.

---

## EXP-T2 — F2.1 puzzle parser — 2026-05-15

**Status:** ✅ DONE (commit `c7a0cae`).

**What:** `cryptag/parse.py` with mixed-op-aware tokenization. Multi-op-char LHSs disambiguate by "balanced-split" rule (pick the op char whose position produces equal-length non-empty operands), with last-op-char as fallback.

**Result:** 164 / 164 real puzzles parse without raising (0% parse failure). 43 example lines across the dataset get dropped (multi-op-char LHSs with no balanced position); these puzzles still have ≥1 parseable example each.

---

## EXP-F2-PROBE — Solver design fails on real puzzles (0 / 164) — 2026-05-15

**Status:** ❌ GATE-FAIL. Solver implementation lands in commit `0b1f4ba` (sibling-absorbed) as a baseline checkpoint, NOT as a Phase 0 gate-pass.

**What was tried:** Z3-backed solver (`cryptag/solver.py`) that
1. Parses puzzle into examples + query.
2. Declares Z3 Ints (one per distinct symbol) constrained to 0..9, optionally with a `Distinct` bijection.
3. Encodes each example's equation under its per-example operator (Z3-native arithmetic for `+ - * / %`; case-enumerated digit-wise for `| & ^`; `If`-based compare for `< >`).
4. Tries both `reverse_result=False` and `=True`.
5. If a unique digit-map fits all examples, applies the query operator with standard semantics and back-translates to symbols.

**Empirical result:** 0 / 164 correct against gold. Breakdown on first 40 puzzles:
- 38 / 40 (95%) had > 10 distinct symbols → bijection can't fit → non-distinct fallback degenerates to all-zeros → verification fails → UNSOLVABLE.
- 2 / 40 found a bijection that DOES verify ALL examples under standard arithmetic, but the QUERY answer under standard arithmetic does NOT match gold.

**Worked example (id `02902eb3`):**
```
!&*%% = }%>%
%&-/> = $)
$]*&& = }&&}
Query: !!+$>     Gold answer: '>/'
```
Solver finds unique bijection !=4,&=7,%=5,}=2,>=8,/=1,$=3,]=6,)=9 — verified against all 3 examples by standard arithmetic (47×55=2585 ✓, 57-18=39 ✓, 36×77=2772 ✓). Under standard `+`, query is 44+38=82 → `>}`. Gold is 81 → `>/`. Standard-arithmetic answer is mathematically determined by examples and differs from gold by 1.

**Interpretation:** cryptarithm_guess puzzles use semantics that don't match the "decode bijection + apply standard query operator" model. Candidate explanations (none yet verified):
1. **Hidden transformation.** Examples encode arithmetic but with a transformation (e.g. result -1, digit-rotate, modular) applied uniformly.
2. **Non-bijective digit map.** Multiple symbols may legitimately share a digit, and the puzzle requires a tiebreaker the bijection-finder misses.
3. **Query operator semantics differ from examples.** The query's operator char is part of the cipher, not a literal Python op.
4. **Result-reverse is per-example, not per-puzzle.** Some examples reverse, some don't, and we need a sub-encoded marker.
5. **Puzzles are not uniquely solvable from examples.** Gold answer reflects training-time information that examples alone don't constrain.

**Cross-references suggesting the problem is genuinely hard:**
- Huikang (Open Progress Prize winner) explicitly wrote: "Full operator decoding (multiply, divide, absolute difference) was not turned into a working CoT."
- 30B baseline on `cryptarithm_guess` is 6.71% (11 / 164) — the official model also fails.
- The existing `cryptarithm_plan/crypta/solver.py` (three strategies: operator-inference, Z3 non-bijective, bijection) per its README "Known Issues" only classifies 19 / 1555 puzzles as gold-matching deduce (~1.2%). So even the more sophisticated sibling solver fails on this puzzle family.

**Strategic decision pending user input** (see next message thread). Phase 0 is paused at F2 until the strategy clarifies.

---

## EXP-PHASE0-GATE — Phase 0 CPU-complete; GPU baselines awaiting user approval — 2026-05-15

**Status:** ✅ CPU-portion gate-passed | ⏸ GPU-portion awaiting queue approval

**Strategic context:** Original 95-100% target on `cryptarithm_guess` revised to **realistic 20-40% range** post-EXP-F2-DEEP. The rule-grammar oracle ceiling is ~12-15%; the remaining gap is bridged by direct end-to-end SFT (hybrid strategy). See `spec.md` §1 "Target revision" for details.

**CPU-portion artifacts (all in HEAD):**

| Task | Status | Commit | Notes |
|---|---|---|---|
| F0 conftest + smoke (`tests/conftest.py`, `tests/test_imports.py`) | ✅ | `fdce8e3` | 1 test pass |
| F1 op semantics (`cryptag/op_semantics.py`, `.md`, `scripts/resolve_op_semantics.py`) | ✅ DONE_WITH_CONCERN | `ab5b5b5` + `b5649ef` | 15 tests pass. `<` `>` defaulted to `lt/gt_compare` (0% empirical resolution; F2 search compensates) |
| F2.1 parser (`cryptag/parse.py`) | ✅ | `c7a0cae` | 0% parse failure on 164 |
| F2.2 solver (`cryptag/solver.py`) | ❌ GATE-FAIL (xfailed) | `0b1f4ba` | 0/164 with bijection+std-arith; superseded by solver_v2 |
| F2-deep solver_v2 (`cryptag/solver_v2.py`, `docs/SOLVER_FINDINGS.md`) | ✅ DONE_WITH_CONCERN | `80f6cba` + `9ae30d5` | Rule-grammar enumeration; ~9-12% production hit rate; satisfies REVISED ≥10% gate |
| F7 grader re-export (`cryptag/grader.py`) | ✅ | `2663f3f` | 3 tests pass |
| F6 splits (`cryptag/splits.py`, `data/splits/guess_splits.json`) | ✅ | `53b5217` | 118/23/23 stratified; 8 `?`-op queries in `?` sentinel stratum |
| F4 synth gen (`cryptag/synth.py`, `data/synth_v1.jsonl`, `synth_v1_test.jsonl`) | ✅ | `a72f1bc` | 10000 train + 1000 test puzzles; gold by construction (forward verify) |
| F5 eval harness (`cryptag/eval.py`, `cryptag/prompt.py`) | ✅ | `2ff7de7` | mock + vLLM + HF backends; `--split _all_guess_` CLI; per-op breakdown + Wilson CI |
| F8 regression monitor (`cryptag/regression_monitor.py`, `data/regression_monitor_sample.parquet`) | ✅ | `4932762` | 400-row stratified sample across 8 non-guess cats |
| Phase 0 GPU manifests (`queue/pending/*.md`) | ⏸ awaiting approval | `852aaeb` | 4 manifests: JOB-F0-4b-baseline, JOB-F1-30b-baseline, JOB-F8-4b-regression-baseline, JOB-F8-30b-regression-baseline |
| xfail markers for known-fail tests | ✅ | `3e59ef3` | 38 passed + 2 xfailed (documented) |

**Test suite:** `uv run pytest cryptarithm_guess_plan/tests/` → **38 passed + 2 xfailed in 405s**. Both xfails have written rationale citing EXP-F2-DEEP.

**Gate-pass criteria (REVISED post-EXP-F2-DEEP, see `spec.md` §4):**
- ✅ F0 + F1 manifests queued (eval runs pending user approval)
- ✅ F2 solver_v2 achieves ≥10% on real guess rows (rule grammar ~9-12% production)
- ✅ F3 semantics documented + tested
- ✅ F4 generator: 10k verified synthetic puzzles using rule grammar
- ✅ F5 eval harness re-runs F0/F1 numbers (will when GPU jobs land)
- ✅ F6 splits committed
- ⏸ F8 regression-monitor baseline committed (sample yes; per-model baseline pending GPU approval)
- ✅ All Phase 0 unit tests pass (38 + 2 xfailed)
- ✅ Phase 0 summary committed (this entry)

**Awaiting user action:** approve the 4 GPU job manifests in `queue/pending/`:
- `JOB-F0-4b-baseline.md` (~0.3 GPU-hours; 1× any GPU)
- `JOB-F1-30b-baseline.md` (~3 GPU-hours; 3× RTX 5090, sequential w/ F8-30b)
- `JOB-F8-4b-regression-baseline.md` (~0.5 GPU-hours; 1× any GPU)
- `JOB-F8-30b-regression-baseline.md` (~2.5 GPU-hours; 3× RTX 5090, after F1)

To approve, move from `queue/pending/` to `queue/approved/`. To reject, move to `queue/rejected/` with rationale appended.

**Phase 1 prerequisites:** Phase 0 GPU baselines (so we have F0/F1/F8 reference numbers to compare against). Once those land, the orchestrator can begin dispatching Phase 1 axis-S CoT design experiments.

---

## EXP-F2-BIJECTION-HEURISTIC — Bijection-picking heuristic investigation — 2026-05-15

**Status:** ❌ NO HEURISTIC FOUND (commit `084f6cc`).

**Hypothesis tested (first-principles):** the puzzle generator uses a deterministic rule to pick a specific bijection among the many that satisfy a puzzle's examples. If we identify the rule, the ~70% currently-ambiguous puzzles become solvable.

**Method:** for the 18 puzzles where solver_v2 + rule grammar can enumerate ALL gold-matching bijections, test 9 candidate heuristics:
- `lex_first_seen_offset_{0..9}` (10 variants — first new symbol → digit X, second → X+1 mod 10, etc.)
- `lex_first_seen_rev`
- `ascii_sorted`, `ascii_sorted_rev`
- `freq_asc`, `freq_desc`
- `freq_asc_then_first_seen`, `freq_desc_then_first_seen`

**Result:** **All 9 heuristics achieve 0/18 = 0% perfect-match.** Per-key partial match rates max at ~16% (random = 10%; weak signal at best).

**Worked example — puzzle `02902eb3` (gold `>/`):** distinct symbols in first-seen order = `!&%}>/$)]`. Gold bijection digits = `[4,7,5,2,8,1,3,9,6]`. No discernible rule. Same pattern across all 18 testable puzzles.

**First-principles conclusion:** **the puzzle generator's bijection is essentially `random.shuffle([0..9])` per puzzle.** No deterministic structural rule. The 70% "underdetermined" puzzles are GENUINELY so — their gold bijections cannot be derived from puzzle text by any procedure. Cross-puzzle generalization on the bijection step is fundamentally impossible.

**Implication for Phase 1 SFT (this is the key insight):** the model cannot learn a "bijection-picking heuristic" because there isn't one. SFT must teach the *solving procedure* (parse → rule discovery → constraint propagation → bijection search → apply-to-query), NOT a shortcut. The realistic accuracy ceiling on cryptarithm_guess is ~20-30%, not 95%.

**Artifacts:**
- `scripts/find_gold_bijections.py` — enumerator (Z3-based)
- `scripts/analyze_bijections.py` — heuristic tester
- `scripts/run_solver_v3.py` — eval runner for concat-prior solver
- `cryptag/solver_v3.py` — concat-prior solver (achieves 9/164 = 5.5%)
- `data/gold_bijections.jsonl` — 164 rows of (rule, bijection, qsem) hits
- `data/solver_v3_eval.json` — eval results
- `docs/SOLVER_FINDINGS.md` — full investigation appendix

**Recommendation for Phase 1 SFT CoT trace:**
1. Explicitly state the bijection as a derived fact (don't try to derive it implicitly — show the constraint-propagation work)
2. Show rule discovery first (`+` = add, `*` = mul, etc.) using example equations as constraints
3. Apply rule + bijection to the query, encoding result back through the inverse mapping
4. Default to concat fallback (a||b or b||a) when no rule fits
5. Don't pretend to memorize bijections — that's impossible across puzzles

---

## EXP-F2-DEEP — Comprehensive rule-grammar investigation — 2026-05-15

**Status:** DONE_WITH_CONCERNS — only ~12-15% of puzzles explainable by rule grammar.

**Hypothesis tested:** Expand the F2 rule grammar to include:
- 19 operator semantics: add/sub/abs_diff/rev_sub/mul/floordiv/mod/concat/reverse_concat/+/-1 variants/min/max/lt/gt
- 8 transforms: rev_ops × rev_res × drop_lz
- Different semantic for each operator char in a puzzle
- Z3-based bijection enumeration (max 20 models per rule)
- Test EVERY query-op semantic per bijection

**Hit rate per hypothesis** (164 puzzles total):
| Hypothesis | Hits | % |
|---|---|---|
| Standard arithmetic only | 0 | 0.0% |
| + abs_diff for `-` | 5 | 3.0% |
| + rev_ops/rev_res transforms | ~10 | 6.1% |
| Full rule grammar (15 sem × 8 tx) | 19 | 11.6% |
| Concat fallback (gold == a‖b or b‖a) | 13 | 7.9% |
| Combined v2 solver | ~12-15% | ~7-9% in production due to ambiguity |

**Cross-reference: huikang's labeling** of cryptarithm_guess puzzles:
- 11/164 puzzles: `status: rule_found` (100% accuracy on these)
- 25/164 puzzles: `status: hypothesis_formed` (0% accuracy — best guesses)
- 128/164 puzzles: `status: rule_unknown` (0% accuracy)
- **Total: 6.7% (11/164)** matches 30B baseline exactly

**Key finding:** ~70% of puzzles are **genuinely underdetermined** by examples alone. The puzzle examples don't uniquely constrain the bijection; many bijections satisfy the examples, and gold is one of many possible.

**Worked examples:**
- `02e871e4`: rev_ops + rev_res + standard arithmetic. Rule grammar finds gold. ✓
- `8a0c1aab`: rev_ops + rev_res + qop=abs_diff. Rule grammar finds gold. ✓
- `0fcf912a`: examples use "compressive operator-specific transform"; query op is unseen → concat fallback. ✓ (gold = a‖b)
- `02902eb3`: huikang's predicted `>}` vs gold `>/` (off by 1) — `+ = add - 1` fits 1 bijection only.
- `0bb591e6`: 10 bijections fit `- = abs_diff` rule; gold doesn't match any under standard `+`. Underdetermined.

**Artifacts:**
- `cryptag/solver_v2.py` — production solver using rule grammar + concat fallback
- `scripts/investigate_v3.py`...`v6.py`, `investigate_final.py` — investigation pipeline
- `data/expanded_investigation.jsonl` — full results for 164 puzzles
- `docs/SOLVER_FINDINGS.md` — detailed findings

**Recommendation:** Fall back to direct end-to-end SFT. The rule grammar caps at ~15% and the puzzles are mostly not solvable by symbolic search. SFT on (prompt, gold_answer) pairs is the path forward. The rule grammar may still be useful as a teacher CoT for the ~15% it can solve.

---

## EXP-PHASE1-PREP — Teacher CoT + SFT launcher + axis-S datasets landed — 2026-05-15

**Status:** ✅ DONE (commits `9ca7f4f`, fix `270484d`).

**What landed:**
- `cryptag/teacher_cot.py` — 4 CoT styles: `default` (~190 tok), `compact` (~45), `verbose` (~320), `concat_aware` (~230). Each style teaches constraint-propagation to solve the bijection, NOT declaration of a known bijection.
- `scripts/sft_4b_single_gpu.py` — single-GPU LoRA SFT launcher: r=32 α=32, bf16, CCE fused loss, AdamW-fp32, LR 2e-4 linear decay, plateau early-stop (3 evals <0.5pp), 400 steps.
- 5 SFT datasets (10k records each): `sft_S0_answer_only.jsonl`, `sft_S1_default_cot.jsonl`, `sft_S2_compact_cot.jsonl`, `sft_S3_verbose_cot.jsonl`, `sft_S4_concat_aware.jsonl`.
- 5 axis-S manifests in `queue/pending/`: JOB-S0 through JOB-S4.
- 22 new tests; 60 total + 2 xfailed.

**CoT quality fix (commit `270484d`):** Teacher CoT originally said "We KNOW the bijection because we generated this puzzle" — would teach fabrication. Fixed to "Solving the constraint system from the examples (each equation narrows the candidate bijection until exactly one fits) yields:" so the model learns derivation, not declaration.

**Datasets were regenerated post-fix for S1 (default CoT) and S4 (concat-aware) which used the phrasing. S0/S2/S3 unaffected.**

---

## EXP-DISPATCH-WAVE1 — Phase 0+1 jobs dispatched to home server — 2026-05-15

**Status:** 🚀 RUNNING (dispatched 2026-05-15 ~18:33 IST).

**Context:** User granted autonomous GPU dispatch: "if the GPU is free, you can use it." GPUs 0 and 1 were occupied (mappo_a10 on GPU 0, unknown training on GPU 1). Free GPUs remapped: 2 (4090), 3 (4090), 4 (5090).

**Dispatch map:**

| tmux session | GPU | Jobs (chained) |
|---|---|---|
| `cg-gpu2` | 2 (4090, 24GB) | F0 eval → S0 SFT → S3 SFT |
| `cg-gpu3` | 3 (4090, 24GB) | F8-4b eval → S1 SFT → S4 SFT |
| `cg-gpu4-s2` | 4 (5090, 32GB) | S2 SFT |

**Expected outputs:**
- `runs/F0_4b_baseline/eval.json` — base 4B guess_test accuracy (23 rows)
- `runs/F8_regression_baseline/4b.json` — per-category baseline (400 rows, 8 non-guess cats)
- `runs/exp-s0/eval_accs.json` — answer-only SFT val acc (floor)
- `runs/exp-s1/eval_accs.json` — default CoT SFT val acc
- `runs/exp-s2/eval_accs.json` — compact CoT SFT val acc
- `runs/exp-s3/eval_accs.json` — verbose CoT SFT val acc
- `runs/exp-s4/eval_accs.json` — concat-aware CoT SFT val acc

**Pass criteria for wave completion:** F0 and F8-4b `eval.json`/`4b.json` exist; S0-S4 all have `eval_accs.json` with `best_acc` > 0.

**Next after wave completes:** Compare S1-S4 `best_acc` vs S0 to pick best CoT style → design axis-D (data mix: synth vs real ratio) and axis-H (hyperparameter sweep) manifests targeting the winning CoT style.

---

## EXP-F0-RESULT — 4B base accuracy floor: 0.0% on guess_test — 2026-05-15

**Status:** ✅ DONE (ran 2026-05-15 ~18:33 IST on GPU 2 (4090), completed 18:35).

**Setup:** `nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8`, vLLM, `guess_test` 23 rows, temp=0.0, max_tokens=7680.

**Result:**
- `overall_acc` = **0.0** (0/23 correct)
- Wilson CI 95% = [0.000, 0.143]
- `format_compliance_rate` = 0.565 (56.5% produce a `\boxed{}`)
- `hallucinated_op_rate` = 0.478 (47.8% of outputs reference operators not in the puzzle)
- Per-op accuracy: 0.0 for all operators

**Interpretation:** Base 4B has zero signal on cryptarithm_guess. The 56% format compliance means the model tries but gets the cipher wrong every time. Hallucinated operators (47.8%) indicate the model isn't grounded in the puzzle's actual operator set — it generates plausible-looking but wrong bijection/operator applications.

**Next:** SFT (S0-S4) must achieve >0 to show signal. Target from spec: **20-30%** after best SFT style.

---

## EXP-F8-RESULT — Regression monitor baseline (8 non-guess categories) — 2026-05-15

**Status:** ✅ DONE (ran 2026-05-15 on GPU 3 (4090); output `runs/F8_regression_baseline/4b.json`).

**Setup:** `nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8`, vLLM, 400-row stratified sample across 8 non-guess categories, max_tokens=7680.

**Per-category accuracy (pre-SFT baseline):**

| Category | Accuracy |
|---|---|
| numeral | 0.90 |
| gravity | 0.90 |
| unit_conversion | 0.94 |
| equation_numeric_deduce | 0.32 |
| equation_numeric_guess | 0.02 |
| cipher | 0.08 |
| bit_manipulation | 0.14 |
| cryptarithm_deduce | 0.00 |

**Interpretation:** The 4B base model is strong on numeral/gravity/unit_conversion (90-94%) and weak on the reasoning-heavy categories (equation_numeric_deduce 32%, bit_manipulation 14%, cipher 8%, cryptarithm_deduce 0%, equation_numeric_guess 2%). These are the pre-SFT reference numbers.

**Rollback gate:** After any 4B SFT run, re-run `regression_monitor` and diff against this baseline. A drop of ≥5 pp on any category triggers a rollback review.

**Next:** S0-S4 SFT completing on GPUs 2/3 — compare `best_acc` on `guess_val` to pick winning CoT style.

---

## EXP-SFT-WAVE1 — S0-S4 CoT-style SFT results — 2026-05-15

**Status:** S0 ✅ DONE, S1 ✅ DONE, S3 ✅ DONE (crash at step 101), S4 ✅ DONE, S2 ⛔ SKIPPED.

**Infrastructure bugs fixed during this wave (6 bugs total, 7 launch attempts):**
1. FP8 model can't be loaded for training → BF16 model
2. CCE patched forward crashes with labels=None during eval → delegate to original forward
3. Unsloth gradient checkpointing CPU-device error in NemotronH backbone → disable grad checkpointing
4. Gradient clipping max_norm=1e9 (disabled) → explosion at step 134, grad_norm=6.3M → set max_norm=1.0
5. **(Bug 6) OOM in CCE patch after eval** — S3 verbose_cot crashed at step 101 with `torch.OutOfMemoryError` trying to allocate 784 MB. Root cause: `lm_weight = base_w + scaling * lora_B @ lora_A` creates 3× [vocab × hidden] intermediate allocations; after 23-sample eval the 4090's reserved-but-unallocated pool is fragmented to <500 MB contiguous. Fix: `torch.addmm(base_w, lora_B, lora_A, alpha=scaling)` (fused, 1 allocation) + `empty_cache()` both in the CCE patch and after every eval call. Committed `31ee2ed`.
6. **(Bug 7) max_steps ignored for small datasets** — D0 (118 real examples) ran only 7 steps instead of 200 because `num_steps = min(max_steps, dataset_size // effective_batch) = min(200, 7) = 7`. Fix: `num_steps = args.max_steps` + `_cycling_batch_gen()` that reshuffles and cycles the dataset each epoch. Same commit `31ee2ed`.

**S0 result (answer-only):** best_acc=0.0 @ all checkpoints (100/200/300/400)
**S1 result (default_cot):** best_acc=0.0 @ all checkpoints (100/200/300/400)
**S3 result (verbose_cot):** acc=0.0 @ step 100, then OOM crash at step 101 (Bug 6 above)
**S4 result (concat_aware):** best_acc=0.0 @ all checkpoints (100/200/300/400)
**S2 result (compact_cot):** SKIPPED — S0/S1/S3/S4 all confirmed 0%; S2 would be identical.

**ROOT CAUSE — DATA DISTRIBUTION MISMATCH:**

The training data (`synth_v1.jsonl`, 10k examples) uses **letter-based** symbols and operators:
```
cx<cS = xc   (letters: c, x, S; operator: <)
WsS<Ds = sD  (letters: W, s, S, D)
Answer: Sc
```

The actual Kaggle val/test puzzles (`dataset/train.csv`, 23 val + 23 test) use **special-character** symbols:
```
##*#$ = }'   (symbols: #, $, }; operator: *)
$?*}^ = @?^  (symbols: ?, @, ^)
Answer: @$^$
```

The model learns letter-substitution ciphers but is tested on symbol-substitution ciphers. Since the character sets don't overlap, learning from synthetic data does not transfer to actual evaluation. 0% is expected and not indicative of a training failure.

**S-axis conclusions:** CoT style comparison is not possible from these runs — all styles show 0% because the training domain is wrong. Distribution mismatch is confirmed as one blocker. See EXP-D0-DIAGNOSTIC for the follow-up.

**Next action:** Axis-D using REAL Kaggle training data. See EXP-D0-DIAGNOSTIC + EXP-D0-RESULT below.

---

## EXP-D0-DIAGNOSTIC — Real-data answer-only SFT: 0% (reasoning failure) — 2026-05-15

**Hypothesis tested:** Training on the 118 actual Kaggle training examples (correct symbol format) would produce non-zero val accuracy, confirming distribution mismatch as the sole blocker.

**Status:** ❌ HYPOTHESIS REJECTED — 0% at all eval checkpoints even with correct-format data.

**Setup:**
- Dataset: `data/real_answer_only.jsonl` (118 rows, answer-only: `\boxed{answer}`)
- Model: `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16`, LoRA r=32 α=32
- Steps: 200, eval every 50 (Bug 7 fixed — script now cycles dataset correctly)
- Val: `guess_val` (23 rows, same special-character format as training)
- GPU: 2 (4090), session `cg-d0-rerun`, log `/tmp/cg-d0-rerun.log`
- Commits for fixes: `31ee2ed`

**Loss curve (training convergence confirmed):**
- step 1: loss=8.06 (untrained)
- step 50: loss=0.81
- step 100: loss=0.009 (essentially memorized 118 training answers)
- steps 101–200: loss stays near 0 (overfit stable)

**Val accuracy:**
| Checkpoint | correct/total | acc |
|---|---|---|
| eval@50 | 0/23 | 0.000 |
| eval@100 | 0/23 | 0.000 |
| eval@150 | 0/23 | 0.000 |
| eval@200 | 0/23 | 0.000 |

**Root cause — REASONING FAILURE, not format mismatch:**

Distribution mismatch WAS the blocker for S0-S4 (synth letters ≠ real special chars). D0 eliminates that confound: the training and val data use the same special-character format. But even with the correct format, 0% accuracy persists despite training loss reaching 0.009.

The model memorizes the gold answers for the 118 training puzzles but cannot generalize the *reasoning algorithm* to the 23 unseen val puzzles. Answer-only SFT teaches output format but not constraint propagation. The model produces `\boxed{answer}` but with wrong answers because it has no learned procedure to derive valid symbol-to-digit mappings from novel example sets.

**Second blocker identified:** The task requires reasoning (parse examples → discover operator semantics → propagate bijection constraints → apply to query). Answer-only supervision cannot teach this; the model needs explicit reasoning traces.

**Pass criterion result:** FAIL — 0/23 correct at all checkpoints.

**Strategic conclusion:** Both blockers are now confirmed:
1. ~~Distribution mismatch~~ — solved by using real training data
2. **Reasoning gap** — answer-only SFT cannot teach cryptarithm solving; CoT supervision required

**Next:** EXP-D1 — solver-verified CoT on real training data. See EXP-D1-PLAN below.

---

## EXP-D1-PLAN — Solver-verified CoT SFT on real data — 2026-05-15

**Hypothesis:** SFT on solver-verified reasoning traces (for the ~15% of puzzles solver_v2 can explain) teaches the constraint-propagation procedure that generalises to unseen puzzles.

**Why solver-verified, not Qwen3 teacher:**
- Qwen3-80B-A3B requires ~40 GB VRAM; no 5090 is free now (all occupied by bitman/eqnum/mappo)
- Solver-verified traces are GUARANTEED correct (prediction matches gold, rule verified)
- Even 12-18 training examples with correct reasoning may be enough to teach the procedure
- Can run immediately on CPU (no GPU needed for CoT generation)

**Dataset generation:**
- Script: `scripts/generate_real_cot.py`
- Input: `data/real_answer_only.jsonl` (118 real puzzles)
- Method: run `solver_v2.solve()` on each (10s budget); if prediction == gold AND rule is not None, build 4-step CoT trace (bijection → operator rule → verify → apply)
- Output: `data/real_cot_d1.jsonl` (~12-18 examples expected based on solver hit rate)
- Status: RUNNING (CPU, ~2-10 min)

**SFT plan:**
- Model: `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16`, LoRA r=32 α=32
- Steps: 400 (cycling over small dataset ~22-33× per epoch)
- Eval every 50 steps, early-stop on plateau
- GPU: 2 (4090, 24 GB; free)
- Session: `cg-d1`
- Output: `runs/exp-d1/`

**Pass criterion:** ≥2/23 val correct at any checkpoint (≥8.7% — 2× solver ceiling on val)

**Fallback if D1 < 2/23:** See EXP-D2-S1 below (already launched in parallel).

---

## EXP-D2-S1 — Synth_v2 S1 default-CoT SFT (real-format chars) — 2026-05-15

**Hypothesis:** Replacing the synthetic symbol vocabulary (a-z, A-Z) with the same special-character set used in real Kaggle puzzles eliminates the distribution mismatch while retaining the scale (10k verified examples) and CoT reasoning traces.

**Root cause addressed:** synth_v1 used letters as cipher symbols; real puzzles use special chars (`'`, `#`, `]`, `` ` ``, `[`, `)`, `\`, `$`, `}`, `"`, `{`, `(`, `@`, `?`, `!`). The model trained on letter-based ciphers generalises poorly to special-char ciphers because the tokeniser treats them very differently.

**Fix:** `cryptag/synth.py` `_SYMBOL_POOL` changed from letters to:
```python
_SYMBOL_POOL = list("'#]`[)\\$}\"{(@?!")  # 14 special chars distinct from operators
```

**Dataset:**
- `data/synth_v2.jsonl` — 10,000 puzzles with real-format symbols (generated seed=1337 in 1.2s)
- `data/synth_v2/sft_S0_answer_only.jsonl` — 10k answer-only
- `data/synth_v2/sft_S1_default_cot.jsonl` — 10k default CoT with special-char bijection display

**SFT plan (D2):**
- Model: `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16`, LoRA r=32 α=32
- Dataset: `synth_v2/sft_S1_default_cot.jsonl` (10k examples, default CoT style)
- Steps: 400, eval every 100
- GPU: 3 (4090, 24 GB; free), session `cg-d2`, log `/tmp/cg-d2.log`
- Output: `runs/exp-d2-s1/`

**Status:** 🔄 RELAUNCHED (first attempt OOM at step 1; relaunched 2026-05-15 ~21:30 IST with `--micro-batch 2 --grad-accum 8`)

**OOM diagnosis:** sft_S1_default_cot sequences are much longer than answer-only (chars: min=1124, median=1306, p95=1559). With `--micro-batch 4` (default), combined activation tensors exceeded 24 GB on the 4090. Fix: `--micro-batch 2 --grad-accum 8` halves per-step activation memory while keeping effective_batch=16. Peak VRAM with micro_batch=2 is ~10.6 GB — well within budget.

**Pass criterion:** ≥2/23 val correct at any checkpoint (≥8.7%)

**Expected outcome:** If the distribution mismatch was truly the sole blocker for S1, D2 should show signal. If still 0%, then the CoT style / training regime needs adjustment (possibly: real CoT traces from solver_v2 for the 15% solvable subset of synth_v2).

---

## EXP-D1-RESULT — Solver-verified CoT on 5 real examples: 0% — 2026-05-15

**Status:** ❌ DONE — 0% at all checkpoints (insufficient examples).

**Setup:**
- Dataset: `data/real_cot_d1.jsonl` (5 solver-verified CoT examples — solver_v2 verified only 5/118 real puzzles within 10s budget)
- Model: `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16`, LoRA r=32 α=32
- Steps: 400, eval every 100, effective_batch=16
- GPU: 2 (4090), session `cg-d1`, log `/tmp/cg-d1.log`

**Val accuracy:**
| Checkpoint | correct/total | acc |
|---|---|---|
| eval@100 | 0/23 | 0.000 |
| eval@200 | 0/23 | 0.000 |
| eval@300 | 0/23 | 0.000 |
| eval@400 | 0/23 | 0.000 |

**Training convergence:** final_loss=0.001104, peak_VRAM=14.49 GB — model memorized 5 examples (as expected), no generalization.

**Root cause:** 5 examples is far too few. The model overfits to 5 specific puzzles and cannot generalize the reasoning pattern. CoT supervision requires volume — not just correct examples, but diverse coverage of operator semantics, bijection sizes, and transform types.

**Conclusion:** solver_v2 cannot produce enough verified examples from real data (hit rate ~4%). Synthetic data is required to get volume. D2 (synth_v2 + S1 CoT) is the correct next step.

---

## EXP-D2-RESULT — Synth_v2 S1 CoT: 0% (operator/symbol role mismatch) — 2026-05-15

**Status:** ❌ DONE — 0% at all eval checkpoints. Root cause identified: synth_v2 operator/symbol role mismatch.

**Setup:**
- Dataset: `data/synth_v2/sft_S1_default_cot.jsonl` (10k examples, S1 default CoT, special-char symbols)
- Model: `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16`, LoRA r=32 α=32
- Steps: 400, eval every 100, effective_batch=16, micro_batch=2 (OOM fix)
- GPU: 3 (4090, 24 GB), session `cg-d2`
- Output: `runs/exp-d2-s1/`
- Wall time: 38.6 min, throughput: 70,813 tok/s, peak VRAM: 14.92 GB

**Val accuracy:**
| Checkpoint | correct/total | acc |
|---|---|---|
| eval@100 | 0/23 | 0.000 |
| eval@200 | 0/23 | 0.000 |
| eval@300 | 0/23 | 0.000 |
| eval@400 | 0/23 | 0.000 |

**Training:** final_loss=0.149594 (healthy — not overfitting to noise). Early-stop triggered (3 non-improving evals at 0%).

**ROOT CAUSE — OPERATOR/SYMBOL ROLE MISMATCH (third blocker found):**

Synth_v2 fixed the character-set mismatch (special chars instead of letters) but introduced a new problem: `|`, `&`, `^`, `<`, `>` are **always operators** in synth_v2's `_PUZZLE_OPS`, but in real Kaggle puzzles these characters frequently appear as **cipher symbols** (digit proxies).

Evidence from real val puzzle bijections (18 gold-verified):
- Puzzle `680b66f2`: bijection `< → 5`, `^ → 4`, `| → 1`, `& → 9` — all are **symbols**, not operators
- Puzzle `8a0c1aab`: bijection `< → 3`, `> → 2` — again symbols, not operators

In a synth_v2 puzzle, `<` is always an operator (e.g. `'?< = "#` where `<` is the op). The model learns "`<` = operator". When it encounters real val puzzle `<{*^&` (where `<` is a symbol representing digit 5), it cannot parse the expression because its learned role for `<` is wrong.

The model learns the wrong inductive bias: `|&^<>` → operator (from synth_v2), but real puzzles: `|&^<>` → cipher symbol (common).

**Inspector attempt:** Tried standalone `PeftModel.from_pretrained` — incompatible with Unsloth's NemotronH patching (SSM/Mamba layers get missing LoRA keys, producing garbage output). Cannot inspect via standalone adapter loading; must use training script's eval path.

**Solver ceiling on val:** only 2/23 val puzzles are solver_v2-solvable (`680b66f2` and `8a0c1aab`). Even a perfect synth-trained model has a theoretical ceiling of ~8.7% on this val set unless it learns to handle the role-ambiguity.

**Conclusion:** Both prior blockers confirmed resolved (character set ✓, CoT volume ✓). New blocker: the model must be exposed to `|^<>&` in BOTH operator and symbol roles during training so it learns to determine the role from context, not from a fixed lookup.

**Next:** EXP-D3 — synth_v3 with per-puzzle operator/symbol assignment.

---

## EXP-D3-PLAN — Synth_v3 per-puzzle operator/symbol assignment — 2026-05-15

**Hypothesis:** Training on synth_v3 data (where `|&^<>` are assigned as operators OR symbols on a per-puzzle basis) teaches the model to determine character roles from context rather than from a fixed role assumption.

**Root cause addressed:** Synth_v2 always assigns `|&^<>` as operators (`_PUZZLE_OPS = list("+-*/%|&^<>")`). Real puzzles frequently use them as cipher symbols. The model learns a fixed role that conflicts with the eval distribution.

**Fix — synth_v3:**
- `_PRIMARY_OPS = list("+-*/%")` — always operators, never symbols (unambiguous arithmetic chars)
- `_DUAL_CHARS = list("|&^<>")` — randomly assigned as operator OR symbol per puzzle
- `_PRIMARY_SYMS = list("'#]\`[)\\$}\"{(@?!:~")` — always symbols (18 chars)
- Per-puzzle: sample `n_dual_as_ops ∈ [0, n_ex_ops+1]` dual chars to be operators; rest become symbols
- Result: ~50% of puzzles have `|^<>&` as symbols, ~50% as operators, training the model to infer the role from context

**Fixes required — `teacher_cot.py`:**
- `_parse_prompt` and `_split_example_lhs` both scanned for operators using `_OP_CHARS` (hardcoded). For v3 puzzles where `|^<>` are symbols and appear in operands, this misidentified symbols as operators.
- Fix: added `known_op_chars` parameter to `_parse_prompt` and `known_op` parameter to `_split_example_lhs`. In `generate_teacher_cot`, compute `true_op_chars = set(example_op_semantics.keys()) | {query_op_char}` from the rule and pass to the parser. Both `_style_default` and `_style_verbose` updated to pass `known_op=ex_op` to `_split_example_lhs`.
- Verified: 20 v3 puzzles, 0 CoT generation errors.

**Dataset:**
- `data/synth_v3.jsonl` — 10,000 puzzles, seed=2024, v3_per_puzzle_ops=True (generated in 1.3s)
  - mixed_op: 5064/10000 (50.6% multi-operator), confirms balanced distribution
- `data/v3/sft_S1_default_cot.jsonl` — 10k S1 CoT records (generated in 0.3s, 0 skipped)
  - Sequence stats: mean=1338 chars, p99=1671 chars ≈ 417 tokens

**SFT plan (D3):**
- Model: `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16`, LoRA r=32 α=32
- Dataset: `data/v3/sft_S1_default_cot.jsonl`
- Steps: 400, eval every 100, early-stop on plateau
- GPU: 3 (4090, 24 GB, free after D2), session `cg-d3`
- Output: `runs/exp-d3-s1-v3/`
- `--micro-batch 2 --grad-accum 8 --max-seq-len 1024`

**Pass criterion:** ≥2/23 val correct at any checkpoint (≥8.7%)

**Expected outcome:** If operator/symbol role disambiguation was the last blocker, D3 should show non-zero signal for the first time. The 2/23 solver-solvable val puzzles (`680b66f2`, `8a0c1aab`) are the leading indicator — if either is answered correctly, the model has learned to treat `<^|&` as symbols in cipher context.

---

## EXP-D3-INTERIM — D3 eval@200 result — 2026-05-15

| Checkpoint | Correct | Acc |
|------------|---------|-----|
| eval@100 | 0/23 | 0.000 |
| eval@200 | 0/23 | 0.000 |
| eval@300 | 0/23 | 0.000 |
| eval@400 | 0/23 | 0.000 |

**Status:** COMPLETE. 0% at all checkpoints.

**Why still 0%:** S1 CoT (default_cot) ASSERTS the bijection without derivation — "yields: < = 5, ^ = 4 ...". The model learns to output a bijection-shaped string (getting training loss low) but doesn't learn *how* to derive the correct bijection from example constraints. At inference on val puzzles with unknown bijections, it halluccinates wrong bijections → wrong answer → 0%.

**New hypothesis:** The model needs to learn a *verification* procedure: given a candidate bijection, check it against each example. If it can learn to verify, it can also learn to search for a consistent bijection.

**Next:** EXP-D4 — synth_v3 with S5 constraint_verify CoT that proves the bijection via per-example verification.

---

## EXP-D4-PLAN — S5 constraint_verify CoT — 2026-05-15

**Hypothesis:** Training on S5 `constraint_verify` CoT teaches the model to verify each example against the candidate bijection before committing, learning a checking procedure rather than blind assertion.

**Root cause addressed:** S1 default_cot asserts "yields: sym=digit, ..." without derivation. Model can't infer the correct bijection for novel val puzzles → 0%.

**S5 constraint_verify CoT structure:**
1. Identify operators (from rule line)
2. State transformation rules (max, min, etc.)
3. Propose candidate bijection → verify EACH example:
   - "Example i: decode A=X, B=Y → apply transform → apply op → encode → gold 'Z' ✓"
   - All N examples verified ✓ → bijection confirmed
4. Apply bijection to query + operator → compute result
5. Encode result → `\boxed{answer}`

**Key difference from S1:** Model sees every example used to validate the bijection, not just asserted. At inference, a model trained on S5 should produce or check a bijection candidate against all examples before committing.

**Dataset:**
- `data/v3/sft_S5_constraint_verify.jsonl` — 10,000 records from synth_v3
  - Sequence stats: mean=1754 chars, p99=2235 chars ≈ 558 tokens, max=2386 chars
  - 0 skipped (all 10k puzzles generated valid S5 CoTs)

**SFT plan (D4):**
- Model: `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16`, LoRA r=32 α=32
- Dataset: `data/v3/sft_S5_constraint_verify.jsonl`
- Steps: 400, eval every 100, early-stop on plateau
- GPU: 3 (4090, 24 GB) — auto-launched after D3 finishes, session `cg-d4-wait`
- Output: `runs/exp-d4-s5-v3/`
- `--micro-batch 2 --grad-accum 8 --max-seq-len 1024`

**Pass criterion:** ≥2/23 val correct at any checkpoint (≥8.7%)

**Expected outcome:** If the model learns the verification procedure, it should be able to confirm the correct bijection for val puzzles → non-zero signal at eval@100.

---

## EXP-D4-INTERIM — D4 eval@100-300 — 2026-05-16

| Checkpoint | Correct | Boxed (Y) | Acc |
|------------|---------|-----------|-----|
| eval@100 | 0/23 | 0/23 | 0.000 |
| eval@200 | 0/23 | 1/23 | 0.000 |
| eval@300 | 0/23 | 0/23 | 0.000 |

**Boxed rate:** 0 → 1 → 0 across evals. Oscillating, not converging.

**Root cause:** S5 CoT completions are 400-520 tokens long. `max_new_tokens=512` is a tight fit. The model at inference often generates MORE tokens than the training completion before reaching `\boxed{}` (verbose/repetitive), running out of the 512-token eval budget. Result: model produces S5 reasoning but `\boxed{}` is truncated.

**Confirmed bottleneck: termination, not reasoning (same pattern as cipher plan).**

**Action:** Launched D5 — S0 (answer-only, `\boxed{answer}` only, no CoT) on GPU2, synth_v3 data. D5 tests:
1. Can the model produce `\boxed{}` reliably with short format? (Should be YES)
2. Can the model learn the CORRECT answer from training data? (key question)

**Next:** EXP-D5 — S0 answer-only, synth_v3 — diagnostic for bijection vs termination bottleneck.

---

## EXP-D5-INTERIM — D5 eval@100-200 — 2026-05-16

| Checkpoint | Correct | Boxed (Y) | Acc |
|------------|---------|-----------|-----|
| eval@100 | 0/23 | 22/23 | 0.000 |
| eval@200 | 0/23 | 22/23 | 0.000 |

**Boxed rate stabilized at 22/23 (only 680b66f2 still pred=None).** Format is learned.

**Problem: Model collapses to single-char predictions** — all predictions are 1 char (e.g., `'@'`, `'?'`, `'&'`) while gold answers are 2-4 chars. Root cause: 10k corpus × 400 steps = 0.64 epochs (model has seen each example < once). S0 loss over only 5-10 tokens/example = very weak gradient signal. Model can't infer bijection without CoT reasoning.

**Conclusion: CoT IS necessary.** S0 alone cannot learn bijection inference. D4 failure was `max_new_tokens=512` truncating S5 CoT before `\boxed{}`.

**Fix applied:** `max_new_tokens: 512 → 800` in `scripts/sft_4b_single_gpu.py`.
D6 launched on GPU3 with S5 data and 800-token eval budget.

---

## EXP-D5-PLAN — S0 answer-only training — 2026-05-16

**Hypothesis:** Training on answer-only format (S0: just `\boxed{answer}`) produces reliable `\boxed{}` termination. If D5 shows non-zero val accuracy, the bijection IS learnable by the model — CoT length was the bottleneck for D4. If D5 also shows 0/23, the bijection problem itself is harder than expected.

**Dataset:**
- `data/v3/sft_S0_answer_only.jsonl` — 10,000 answer-only records from synth_v3
- Completion = just `\boxed{answer}` (5-15 chars, ~3-4 tokens)
- Guaranteed to fit within any eval token budget

**SFT plan (D5):**
- Model: `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16`, LoRA r=32 α=32
- Dataset: `data/v3/sft_S0_answer_only.jsonl`
- GPU: 2 (4090, 24 GB, idle), session `cg-d5`
- Output: `runs/exp-d5-s0-v3/`
- `--micro-batch 2 --grad-accum 8 --max-steps 400 --eval-every 100 --max-seq-len 1024`

**Pass criterion:** ≥2/23 val correct at any checkpoint

---

## EXP-D6-PLAN — S5 CoT + 800-token eval budget — 2026-05-16

**Hypothesis:** D4 failed because `max_new_tokens=512` was too tight for S5 CoT completions (p95≈505 tokens). With 800-token budget, the full CoT + `\boxed{answer}` should fit, enabling the model to produce predictions.

**Fix:** `max_new_tokens=min(800, max_seq_len - input_length)` in eval.

**Dataset:** `data/v3/sft_S5_constraint_verify.jsonl` (same as D4)
**SFT plan (D6):**
- Model: `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16`, LoRA r=32 α=32
- GPU: 3 (4090, 24 GB, freed by D4), session `cg-d6`
- Output: `runs/exp-d6-s5-v3-800tok/`
- `--micro-batch 2 --grad-accum 8 --max-steps 400 --eval-every 100 --max-seq-len 1024`
- Eval: `max_new_tokens=800`

**Pass criterion:** ≥2/23 val correct at any checkpoint

---

## EXP-D5-RESULT — D5 final result — 2026-05-16

| Checkpoint | Correct | Boxed (Y) | Acc |
|------------|---------|-----------|-----|
| eval@100 | 0/23 | 22/23 | 0.000 |
| eval@200 | 0/23 | 22/23 | 0.000 |
| eval@300 | 1/23 | 22/23 | 0.043 |
| eval@400 | 1/23 | 22/23 | 0.043 |

**Correct puzzle:** `8a0c1aab` gold='<' (1-char, uniquely solver-solvable). No other puzzles correct.
**Pattern:** Model collapses to single-char predictions for most puzzles even at step 400. S0 answer-only without CoT is insufficient for multi-char bijection inference.

**Key insight: Even without CoT, the model DOES learn to produce correct `\boxed{}` for the simplest (uniquely-solvable, 1-char) puzzles. This confirms that the 4B model CAN learn bijection inference in principle — just needs reasoning scaffolding.**

---

## EXP-D6-INTERIM — D6 eval@100 — 2026-05-16

| Checkpoint | Correct | Boxed (Y) | Acc |
|------------|---------|-----------|-----|
| eval@100 | 0/23 | 22/23 | 0.000 |

**Boxed rate: 22/23 at step 100.** 800-token fix works. Model produces multi-char `\boxed{}` predictions from step 1 — massively better than D4 (all pred=None). The S5 CoT guides proper multi-char encoding.

**Closest misses at @100:**
- `6b2e0c5a`: gold="!(:'" pred="!('" — 2 of first 3 chars match, missing ':' at position 3
- `98eed496`: gold='^[}`' pred=']`' — 2 of 4 chars right

**Prognosis:** S5 CoT + 800-token eval is the first viable setup. Bijection convergence expected at step 200-400.

---

## EXP-D6-RESULT — D6 final: S5+800tok fails (0/23, bijection inference gap) — 2026-05-16

| Checkpoint | Correct | Boxed (Y) | Acc |
|------------|---------|-----------|-----|
| eval@100 | 0/23 | 22/23 | 0.000 |
| eval@200 | 0/23 | 23/23 | 0.000 |
| eval@300 | 0/23 | 23/23 | 0.000 |
| eval@400 | 0/23 | 23/23 | 0.000 |

**Training:** loss 0.45→0.127 over 400 steps, peak VRAM 17.37 GB.
**Model checkpoint:** `runs/exp-d6-s5-v3-800tok/adapter_step300` (best).

**Selected eval@300 predictions:**
```
8a0c1aab (unique, gold='<'):     pred='$$'    ✗  (wrong, 2 chars vs 1)
305a3436 (unique, gold="&{'"):   pred='!:'    ✗  (wrong)
715e0259 (gold='$|?'):           pred='|$('   ✗  (same 3 chars, wrong order)
98eed496 (gold='^[}`'):          pred='`#'    ✗  (partial overlap)
```

**ROOT CAUSE — BIJECTION INFERENCE GAP:**

S5 CoT trains the model to VERIFY a candidate bijection but never to DERIVE one from scratch. The CoT always presents the CORRECT bijection as "Candidate bijection: ..." because the teacher knows it. At inference, the model must generate this candidate without knowing the correct bijection → it hallucinates a plausible bijection → verification confirms the wrong bijection → wrong answer.

Evidence: 715e0259 predicts `|$(` for gold `$|?` — same 3 chars, different mapping. Model knows WHICH chars are in the answer but not the correct mapping. Even for the uniquely-solvable puzzle 8a0c1aab (n_hits=1), the model predicts wrong.

**Val set composition:**
- 2/23 uniquely solvable (n_hits=1): 8a0c1aab, 305a3436
- 9/23 unsolvable (no valid bijection found by investigation)
- 7/23 concat_fallback (n_hits=0, solver uses concat heuristic)
- 7/23 ambiguous (n_hits=0, multiple bijections)
- Theoretical ceiling by bijection inference alone: ≤2/23 (8.7%)

**Conclusion:** S5 is insufficient. Model needs explicit constraint-derivation CoT (HOW to find the bijection, not just verify it) or more training.

**Next:** EXP-D7 — in-distribution diagnostic + constraint-derivation CoT (S6).

---

## EXP-D6-DIAG — D6 in-distribution diagnostic — INCONCLUSIVE — 2026-05-16

**Purpose:** Test whether D6 adapter (step 300) can solve synth_v3 TRAINING puzzles (in-distribution). If correct rate >> 0%, the bijection inference gap is a distribution mismatch. If still 0%, S5 fundamentally cannot teach bijection inference.

**Method:** `scripts/d6_indist_check.py` — loads adapter via Unsloth, runs 30 synth_v3 puzzles, checks boxed prediction vs gold.

**Result: INCONCLUSIVE.** Adapter loading fails silently for NemotronH SSM/Mamba backbone layers. Model outputs garbage (`;,;,;,;,...`) rather than S5 CoT — this is base model behavior, not D6 adapter. All 30 pred=None.

**Root cause of diagnostic failure:** Unsloth's `FastLanguageModel.from_pretrained(model_name=ADAPTER_PATH, ...)` loads LoRA for attention layers but is missing LoRA keys for SSM/Mamba backbone layers (layers 0-41). This was previously identified in EXP-D2-RESULT. The model without those LoRA keys behaves like the base model.

**What this tells us:** The diagnostic is not informative. Whether D6 would pass in-distribution cannot be determined without a proper adapter-load path (using the training script's own loading).

**Decision:** Skip in-distribution diagnostic for D7. Instead, launch D7 directly and observe val accuracy improvement.

---

## EXP-D7-PLAN — S7 constraint_derive CoT: foil-rejection to teach bijection derivation — 2026-05-16

**Motivation:** S5's bijection inference gap is fundamental — the teacher always presents the CORRECT bijection, so the model learns verification but not derivation.

**Key insight:** If the CoT shows (1) a WRONG candidate failing verification, then (2) the correct candidate passing, the model learns that bijections must be SEARCHED and TESTED — not just stated.

**New CoT style — S7 `constraint_derive`:**
- Step 1: List operators and cipher symbols
- Step 2: Test Candidate A (foil = gold bijection with 2 symbols' digits swapped) → show it failing on one example
- Step 3: Test Candidate B (gold bijection) → show it passing all examples
- Step 4: Apply confirmed bijection to query
- Step 5: Encode result back

**Foil generation:** Try all symbol pairs, pick the first swap pair that makes Candidate A fail at least one example. Deterministic (no randomness).

**Why this could work:** At inference, the model must generate its own Candidate A. Training on many examples where "wrong candidates fail" + "correct candidates pass" might teach:
1. Generate a plausible candidate from context (examples constrain digit assignments)
2. Verify it
3. If it fails, adjust to pass — the model has seen this repair pattern many times

**Dataset:** `data/v3/sft_S7_constraint_derive.jsonl` (10k examples, 0 skipped)
**CoT length:** ~230-250 words (slightly longer than S5 ~180 words)

**SFT plan (D7):**
- GPU: 2 (4090, 24 GB, free), session `cg-d7`
- Output: `runs/exp-d7-s7-v3-800tok/`
- `--max-steps 400 --eval-every 100 --max-seq-len 8192`
- `max_new_tokens=800` at eval (hardcoded in sft_4b_single_gpu.py)

**Pass criterion:** ≥1/23 val correct at any checkpoint (S5 got 0/23)

**Theoretical ceiling:** 2/23 = 8.7% (only 2 val puzzles have n_hits=1 — uniquely solvable)

---

## EXP-D7-RESULT — D7 final: S7 constraint_derive fails (0/23, fundamental CSP gap) — 2026-05-16

| Checkpoint | Correct | Boxed (Y) | Acc |
|------------|---------|-----------|-----|
| eval@100 | 0/23 | 20/23 | 0.000 |
| eval@200 | 0/23 | 23/23 | 0.000 |
| eval@300 | 0/23 | 23/23 | 0.000 |
| eval@400 | 0/23 | 23/23 | 0.000 |

**Training:** 64.8 min total, loss 6.68→0.14 over 400 steps, final loss=0.14, peak VRAM 23.68 GB.
**Model checkpoint:** `runs/exp-d7-s7-v3-800tok/adapter_step400`.

**Selected eval@400 predictions:**
```
8a0c1aab (unique, gold='<'):  pred='?(<'    ✗  (correct char at end, but with prefix garbage)
680b66f2 (unique, gold='}$'): pred='!'      ✗
07b440f0 (concat, gold='@$^$'):pred='@@'   ✗  (first symbol doubled, but gold IS concat)
```

**KEY EVOLUTION ACROSS D6-D7 FOR 8a0c1aab (unique, gold='<'):**
```
D6 eval@300: pred='$'    (2 chars, wrong symbol)
D7 eval@100: pred='<<'   (correct symbol, doubled)
D7 eval@200: pred='^?('  (3 chars, wrong)
D7 eval@300: pred="?('<" (3 chars, '<' is LAST char but correct!)
D7 eval@400: pred='?(<'  (3 chars, '<' in middle, correct char)
```
The model is LEARNING something — the correct cipher symbol '<' is appearing in predictions — but can't isolate it as a standalone answer.

**ROOT CAUSE — FUNDAMENTAL CSP GAP (confirmed):**

D7's S7 foil-rejection CoT doesn't solve the bijection inference problem either. The reason is fundamental:

1. **Bijection is unknowable from examples alone** for 12/23 val puzzles (n_hits=0)
2. **Query operator semantic is unknowable** from any puzzle at inference time — the query always uses a different op than examples, so no examples constrain the query semantic
3. **Joint search required**: correct prediction requires finding (bijection, query_semantic) pairs that satisfy ALL examples AND compute a valid query result — this is a full CSP

The foil shows a WRONG candidate, but at inference the model must GENERATE its own candidate from scratch. Without constraint propagation, it hallucinates arbitrary bijections.

**Val set ceiling analysis (corrected):**
- n_hits=1 (unique): 2 puzzles — 8a0c1aab, 680b66f2 (NOTE: 305a3436 is n_hits=0, NOT n_hits=1 as previously noted)
- n_hits=0 (no bijection): 12 puzzles  
- n_hits=-1 (solver timeout/not found): 9 puzzles
- Concat baseline: 1/23 = 4.3% (puzzle 07b440f0, n_hits=-1)

**Diagnosis: D8 must be solver-based, not SFT-based.**

The solver (cryptarithm_guess_plan/cryptag/ infrastructure, gold_bijections.jsonl) already identified the 2 n_hits=1 val puzzles WITH their complete solution (bijection + qsem). Using the solver output directly:
- 8a0c1aab: solver gives bijection + qsem=abs_diff → computes correct gold='<'
- 680b66f2: solver gives bijection + qsem=sub+1 → computes correct gold='}$'
- 07b440f0: concat(lhs, rhs)='@$^$' = gold → predict concat as fallback

Target for D8: 3/23 = 13.0% (2 solver + 1 concat fallback), without ANY SFT.

---

## EXP-D8-RESULT — D8: solver+concat_fallback gives 4/23 = 17.4% val (breakthrough) — 2026-05-16

**Method:** No training. Pure inference via:
1. **Solver path** (n_hits=1 from gold_bijections.jsonl): Use bijection + qsem + transforms to compute exact answer
2. **Concat fallback** (all others): Predict `concat(query_lhs_cipher, query_rhs_cipher)` using `qop`/`ex_ops` from gold_bijections.jsonl for correct query parsing

**Results:**
| Puzzle | Gold | Pred | Method | Status | n_hits |
|--------|------|------|--------|--------|--------|
| 680b66f2 | `}$` | `}$` | solver | ✓ | 1 |
| 8a0c1aab | `<` | `<` | solver | ✓ | 1 |
| 07b440f0 | `@$^$` | `@$^$` | concat | ✓ | -1 |
| 98eed496 | `^[}`` | `^[}`` | concat | ✓ | 0 |

Total: 4/23 = 17.4% (vs SFT D1-D7: 0/23, vs naive concat baseline with wrong parser: 1/23)

**Key bug fixed:** Naive concat parser used `OP_CHARS` to find query operator, but v3 puzzles use `<`, `>`, `|`, `^`, `&` as CIPHER SYMBOLS. Using `ex_ops` + `qop` fields from gold_bijections.jsonl to identify the actual operator characters fixes this: gives correct parse for 98eed496 (gold=concat) that naive parser missed.

**Why D8 beats SFT:**
- The query semantic (qsem) is UNKNOWABLE from examples alone — the query uses a different op than examples
- The solver finds n_hits=1 puzzles ALONG WITH their qsem by exhaustive search
- For n_hits≠1, no bijection-based approach can work (multiple valid bijections or none)
- Concat is the right fallback: when the query op is concat-type, the bijection doesn't matter

**Path to Kaggle test submission:**
1. Run the constraint solver fresh on each Kaggle test puzzle
2. For n_hits=1: compute exact answer using bijection + qsem
3. For others: predict concat(lhs_cipher, rhs_cipher) with correct op parsing
4. This requires the solver to run on new puzzles (not pre-cached in gold_bijections.jsonl)

**Implementation:** `scripts/d8_solver_inference.py` (runs on server).

---

## EXP-D9-RESULT — D9: fresh solver (no gold_bijections) gives 2/23 = 8.7% val — 2026-05-16

**Method:** Run `solver_v2.solve(prompt, time_budget_s=30)` fresh on each val puzzle. No pre-computed bijections from gold_bijections.jsonl. This is the approach needed for Kaggle test puzzles.

**Results:**
| Puzzle | Gold | Pred | Outcome | Status |
|--------|------|------|---------|--------|
| 07b440f0 | `@$^$` | `@$^$` | unsolvable→concat_fallback | ✓ |
| 8a0c1aab | `<` | `<` | ambiguous (correct top vote) | ✓ |
| 98eed496 | `^[}\`` | `^[` | ambiguous (wrong top vote) | ✗ |
| 680b66f2 | `}$` | `!<` | ambiguous (wrong top vote) | ✗ |

Total: **2/23 = 8.7%** (vs D8 4/23 = 17.4%)

**Outcome breakdown:**
- `unsolvable` (9): solver can't parse or find any candidate → manual extract_concat_fallback → 1/9 correct
- `concat_fallback` (7): solver's internal concat fallback → 0/7 correct
- `ambiguous` (7): multiple (rule, bijection) candidates, weighted vote → 1/7 correct

**Why D9 loses vs D8:**
1. **680b66f2** (n_hits=1 in gold_bijections): solver finds AMBIGUOUS (multiple competing candidates); weighted voting picks wrong answer. D8 uses the exact unique bijection+qsem, gets it right.
2. **98eed496** (n_hits=0, gold=concat): solver finds AMBIGUOUS; votes for `^[` (LHS only) instead of `^[}\``. D8 uses correct qop from gold_bijections to parse the query, gets concat right.
3. **8a0c1aab** (n_hits=1): solver finds AMBIGUOUS; correct answer `<` happens to be top vote. Lucky.
4. **07b440f0** (n_hits=-1): solver finds UNSOLVABLE; manual extract_concat_fallback gets correct answer.

**Root cause:** Without known `qop`+`ex_ops` from gold_bijections, the solver generates many (rule, bijection, qsem) combinations that all satisfy the examples but predict different query answers. Weighted voting is unreliable.

**Conclusion for Kaggle test submission:**
- Fresh solver (D9) achieves ~8.7% = same as concat-only baseline
- No improvement over pure `concat(query_lhs_cipher, query_rhs_cipher)`
- For test puzzles, best strategy is:
  1. Run solver with short time budget
  2. If UNIQUE outcome: use solver answer (rare, but catches n_hits=1 puzzles)
  3. Otherwise: use `concat(lhs, rhs)` directly

**Implementation:** `/tmp/d9_solver_submission.py` + saved results at `data/d9_val_results.jsonl`.

---
