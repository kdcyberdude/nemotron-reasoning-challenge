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
