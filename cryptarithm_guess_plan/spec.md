# Cryptarithm GUESS Uplift on Nemotron — Design Spec

**Author:** Claude (with Karandeep)
**Date:** 2026-05-15
**Status:** Draft → user review pending
**Competition deadline:** 2026-06-15 (~31 days)
**Sibling workstreams:**
- `cryptarithm_plan/` — broader cryptarithm uplift (covers deduce + general); continues independently
- `cipher_plan/` — parallel cipher-category uplift; independent

---

## 1. Goal

Push held-out accuracy on **`category == cryptarithm_guess`** (164 rows in `dataset/train.csv`) from baseline (~6.71% on 30B per user-supplied numbers) toward the **best achievable accuracy** on a 4B Nemotron dev proxy, then transfer the winning stack cold to NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 for the Kaggle submission.

### Target revision (post-EXP-F2-DEEP)

The original 95-100% target turned out to be infeasible. After a deep investigation (see `CRYPTARITHM_GUESS_LOG.md` EXP-F2-DEEP and `docs/SOLVER_FINDINGS.md`), the empirical reality is:

- **~12-15% (≈19-25 puzzles) of cryptarithm_guess puzzles are explainable by symbolic rule-search** across a rich grammar (19 op-semantics × 8 transforms × bijection enumeration).
- **~6.7% (11/164) is huikang's manual labeling ceiling** — even with human-in-the-loop investigation, only this many puzzles can be confidently rule-determined.
- **30B baseline matches at 6.71%** — the official Nemotron also tops out near this ceiling.
- **~70% of puzzles are genuinely underdetermined** — multiple bijections satisfy the examples and gold corresponds to one of them; no inference from examples alone uniquely picks gold.
- **~10% are "compressive" / operator-specific** — the operator chars in the puzzle don't map to standard arithmetic; each does something idiosyncratic.

**Revised primary target:** push 4B accuracy to **20-40% on `cryptarithm_guess` test split**, primarily by combining:
1. **Solver-teacher SFT (~12% ceiling):** SFT on the solver-derivable puzzles, with full reasoning CoT.
2. **Direct end-to-end SFT (rest):** train on (prompt, gold_answer) pairs from synthetic + held-in real guess data to memorize patterns and improve general reasoning.
3. **Inference-time prompt engineering** (per Phase 3) to compound any gains.

Reaching ~40% represents +33pp (~54 puzzles correct vs baseline 11). Beyond ~40% likely requires either an oracle-quality external solver (not available) OR a fundamentally different approach (e.g., distillation from a much larger model that has memorized similar puzzles).

### Resource-allocation context

Per user-supplied baseline data, the higher-leverage categories are:
- `bit_manipulation` (87.77%, 1602 puzzles): +12pp = +192 puzzles
- `equation_numeric_deduce` (90.77%, 596 puzzles): +9pp = +54 puzzles
- `cryptarithm_guess` (this initiative, 164 puzzles): +33pp = +54 puzzles

This initiative continues because (a) it's authorized work in flight; (b) the same techniques may transfer to `equation_numeric_guess` and `cryptarithm_deduce` (combined +775 puzzles potential); (c) Phase 0 foundation has been built and partial value (~12%) is achievable. But the relative effort vs reward is now well understood.

**Primary metric.** Accuracy on a deterministic held-out subset of the 164 `cryptarithm_guess` rows under Kaggle inference parameters (temp 0.0, top_p 1.0, max_tokens 7680, vLLM, LoRA rank ≤ 32).

**Secondary metrics.**
- Per-operator accuracy breakdown across the 10 operator chars (`+ - * / % | & ^ < >`).
- Format-compliance rate (`\boxed{…}` extraction succeeds).
- Hallucinated-operator rate (model invents operators not in puzzle/grammar).
- CoT length distribution (must stay under 7680-token cap; reject training samples >6500 tokens).

**Non-goals.**
- Improving `cryptarithm_deduce` (handled by `cryptarithm_plan/`), or any other category (numeral/gravity/unit_conversion/cipher all ≥99%).
- Producing a Kaggle submission directly from 4B (4B is dev only).
- Tool use at submission (vLLM only, no REPL allowed during evaluation).
- Replacing the base model (Nemotron-3-Nano-30B-A3B-BF16 is fixed by competition).

---

## 2. Why cryptarithm_guess is the way it is

A `cryptarithm_guess` puzzle is a **digit-substitution cipher with an operator-mismatch query**:

```
In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
>(+`& = }`
>>+}? = `]:
''+#} = '::
``+#' = `(:
Now, determine the result for: ((-&}
```
**Answer:** `'}&'`

What's going on:
- **Symbols are digits.** Each printable non-operator char in the LHS/RHS maps to a unique digit 0–9 (typically a bijection over the symbols that appear).
- **Operators are literal.** Characters from `{+, -, *, /, %, |, &, ^, <, >}` are the actual arithmetic operations. They are NOT substituted.
- **Examples constrain the digit map.** The 3-5 examples constrain (operator-known) the digit↔symbol bijection. Often examples use DIFFERENT operators ("mixed-operator examples").
- **Query uses a new operator.** The query line uses an operator that did NOT appear in any example. The model must apply standard arithmetic semantics for that operator, using the digit map decoded from the examples.

**This is a constraint-satisfaction problem with deterministic answers — NOT an abstention problem.**

The Cryptarithm_guess_research.md doc's abstention/UNKNOWN strategies (FISCORE, conformal abstention, G-NLL pessimistic scoring) target a different problem (OOD with abstention bonus). Kaggle uses plain accuracy with no abstention reward: **abstaining = wrong = 0**. We disable abstention as a submission tactic. We retain abstention only as an internal signal during inference ensembling (to pick the most-confident answer across prompt variations).

### 2.1 Empirical profile of the 164 guess puzzles

(From `dataset/train.csv` filtered by `category == cryptarithm_guess`.)

| Aspect | Value |
|---|---|
| Total guess puzzles | 164 |
| Operator chars seen (example positions, count) | `*` 73, `<` 71, `\|` 71, `^` 68, `-` 67, `&` 67, `/` 66, `>` 64, `+` 64, `%` 59 |
| Operator chars seen (query positions, count) | `-` 41, `+` 37, `*` 33, `^` 30, `<` 27, `\|` 24, `&` 24, `>` 23, `/` 22, `%` 21 |
| Answer length distribution | min 1, p25 2, median 3, p75 4, max 4 |
| Examples per puzzle | typically 3–5 |
| Operands per equation | typically 2 |
| Operand width | typically 2–4 digits |
| Baseline 30B accuracy (user-supplied) | 6.71% (11/164) |

Mixed-operator examples are common — many puzzles use 2–3 different operator chars across their example block. The existing `cryptarithm_plan/crypta/solver.py` assumes one operator across all examples and therefore fails on most guess puzzles (this is "Known Issue #1" in `cryptarithm_plan/README.md`).

### 2.2 Operator semantics — initial hypothesis (Phase 0 F3 verifies)

| Char | Likely semantics | Notes |
|---|---|---|
| `+` | integer add | standard |
| `-` | integer subtract | standard |
| `*` | integer multiply | standard |
| `/` | integer floor-divide | division-by-zero edge case |
| `%` | integer modulo | needs sign convention check |
| `\|` | digit-wise OR (positional) | not Python `\|` on ints — likely zip-and-OR-by-digit |
| `&` | digit-wise AND (positional) | same shape |
| `^` | digit-wise XOR (positional) | same shape |
| `<` | unclear — candidates: shift-left, less-than (0/1), min | needs empirical resolution |
| `>` | unclear — candidates: shift-right, greater-than, max, reverse-concat | needs empirical resolution |

Plus a possible **result-reverse transform** observed in ~50% of cryptarithm puzzles per huikang's notes (cryptarithm_plan/spec.md §2). The transform may or may not apply on a per-puzzle basis.

Phase 0 task F3 resolves the ambiguous cases by exhaustive search over candidate semantics against the 164 guess rows (and the 659 deduce rows when needed).

---

## 3. Dev environment

| Item | Value |
|---|---|
| **Experimentation model** | nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8 **(ALL training + eval runs use 4B; 30B is forbidden in experimentation per user 2026-05-15)** |
| Final submission model | nvidia/Nemotron-3-Nano-30B-A3B-BF16 (reserved for the FINAL adapter, built once Phase 1-3 insights are validated on 4B) |
| Hardware | Home server `192.168.1.65`: 3× RTX 5090 (32 GB) + 3× RTX 4090 (24 GB) |
| **Per-job GPU budget** | **1 GPU per training/eval job** (so multiple jobs run in parallel). Free GPU indices as of 2026-05-15: 0, 1, 4. |
| Access | SSH + tmux from local Mac; tmux skill is default |
| Package manager | `uv` per global skill preference |
| Inference engine | vLLM (Kaggle-scoring-equivalent) + HF generate (Mac dev) |
| LoRA rank | **r=32, α=32** for ALL experiments (submission cap is r≤32; we never exceed it to avoid transfer-time rank-shrinking risk) |
| Adjacent infra | `scripts/nemotron_sft_multigpu_balanced.py`, `docs/SFT_HP_SEARCH_FINAL_RECOMMENDATION.md` (r=64 α=128 lr=5e-4 const adamw_fp32 GC=hf @ MAX_SEQ=16000) |

### Experimentation discipline (per user 2026-05-15)

**Why only 4B during experimentation:** the goal of Phase 0-3 is to discover *techniques* — prompting, dataset construction, CoT design, RL environments, fine-tuning methods, etc. — that improve accuracy on the 4B model. Once we know which techniques work, the user will rebuild the FINAL model on the 30B base. This separation:
- Keeps iteration speed high (4B trains and evals 5-10× faster than 30B).
- Enables many parallel experiments (one GPU per job, 3 GPUs free → up to 3 parallel runs).
- Avoids burning 30B GPU-hours on dead-end techniques.
- Forces every experiment to articulate a clear *technique hypothesis* rather than a "throw more compute at 30B" hope.

**First-principles check before each Phase 1+ experiment:** does the proposed experiment test a NEW technique, or merely scale an existing one? If only scaling, defer. Each experiment must produce a transferable insight, not just a leaderboard delta.

---

## 4. Phase 0 — Foundation (no GPU)

This phase is the **gate**. No Phase 1+ experiments fire until every Phase 0 artifact exists, has tests, and is committed.

All Phase 0 tasks are dispatchable as **parallel CPU sub-agents** (no GPU needed). Use `Agent` tool with `subagent_type="general-purpose"` and self-contained prompts.

### F0 — 4B baseline (no LoRA, vLLM)

Establish the floor. Run the unmodified 4B on the 164 `cryptarithm_guess` rows with Kaggle inference parameters.

| Property | Value |
|---|---|
| Dispatch | One sub-agent; one queued GPU job (small, ~30 min) |
| GPU | 1× any (eval-only, ~2GB VRAM for 4B-FP8) |
| Output | `runs/F0_4b_baseline/eval.json` with per-operator breakdown |
| Acceptance | Number committed; baseline accuracy ≤ 0.10 (sanity: 4B should be worse than 30B's 0.067) |

### F1 — 30B baseline (no LoRA, vLLM)

Sanity-check user-supplied baseline. Run unmodified 30B on the same 164 rows.

| Property | Value |
|---|---|
| Dispatch | One sub-agent; one queued GPU job (~1h) |
| GPU | 3× 5090 or 3× 4090 (tensor parallel) |
| Output | `runs/F1_30b_baseline/eval.json` |
| Acceptance | Accuracy within ±2pp of user-supplied 6.71% (11/164). If not, investigate before proceeding. |

### F2 — Mixed-operator-aware solver (`cryptag/solver.py`)

The keystone of this initiative. The solver:

1. **Parses puzzle text** into a list of `(LHS, op_seq, RHS)` triples plus a query `(LHS, op_seq)`.
   - LHS and RHS are sequences of digit-symbols with embedded operator chars.
   - Tokenization rule: operator chars are the set `{+, -, *, /, %, |, &, ^, <, >}`; everything else is a digit-symbol.
2. **For each puzzle, enumerates candidate digit-symbol bijections** that satisfy ALL example equations simultaneously under their per-example operator. Uses Z3 finite-domain solver over digits 0..9.
3. **Handles result-reverse transform** as a global per-puzzle flag (try both, accept whichever gives consistent solutions).
4. **For the query, applies the inferred digit map and the query's operator** to compute the answer.
5. **Returns** `(answer_str, n_consistent_maps, rule_signature, solver_confidence, reasoning_trace)`.

Reasoning trace structure (becomes the teacher CoT in Phase 1):

```
1. Identify operators: examples use {+}, query uses {-}
2. List symbols: > ( ` & } ?
3. Enumerate consistency over examples:
   - From ">(+`& = }`": >·10 + ( + `·10 + & = }·10 + `
   - From ">>+}? = `]:": ...
4. Z3 solves: > = 2, ( = 1, ` = 3, & = 4, } = 5, ? = 6, ...
5. Query "((-&}": apply (=1, &=4, }=5: 11 - 45 = -34
   - Apply standard arithmetic for '-': 11 - 45 = -34
6. Result-reverse check: no reverse needed (no consistent reverse-result mapping fits examples)
7. Map back to symbols: -34 → since negative not in symbol set → check 11-45=-34, or alternative interpretation?
8. Final answer: '}&' (digit string under inferred map)
```

| Property | Value |
|---|---|
| Dispatch | One sub-agent (CPU-only Python work) |
| Acceptance | (a) ≥80% solver-vs-gold on the 164 cryptarithm_guess rows (≥132/164); (b) 100% solver-vs-gold on a 100-row synthetic test set where we control the ground truth; (c) all unit tests pass (≥10 cases); (d) handles mixed-operator examples (Phase 0 F4 generates synthetic puzzles to stress this) |
| Imports allowed | Z3 (existing dep), `cryptarithm_plan/crypta/grammar.py` (read-only operator definitions if compatible) |
| Forks | New file `cryptag/solver.py`; do NOT modify `cryptarithm_plan/crypta/solver.py` |

### F3 — Operator-semantics resolver (`cryptag/op_semantics.py`)

Resolve the ambiguous operator semantics empirically. For each ambiguous op (`<`, `>`, possibly `|`, `&`, `^`), enumerate candidate semantics (e.g., `<` ∈ {shift_left, less_than, min, lt_compare, prepend}) and pick the one whose solver consistency on real puzzles is highest.

| Property | Value |
|---|---|
| Dispatch | One sub-agent |
| Acceptance | All 10 operator chars have a documented semantics in `cryptag/op_semantics.md` with consistency rate ≥0.95 on the real puzzles where they appear |
| Output | `cryptag/op_semantics.py` (Python implementations) + `cryptag/op_semantics.md` (rationale + evidence) |

### F4 — Synthetic puzzle generator (`cryptag/synth.py`)

Generate synthetic `cryptarithm_guess`-style puzzles with controlled OOD properties.

Generator parameters:
- `n`: number of puzzles
- `seed`: RNG seed
- `operator_quota`: dict mapping op → target fraction (defaults to balanced over the 10 ops; never one op >25%)
- `mixed_op_fraction`: fraction of puzzles where examples use ≥2 different operators (default 0.50; matches real)
- `ood_query_fraction`: fraction of puzzles where query operator never appears in examples (default 1.00 — this is the whole point)
- `result_reverse_fraction`: 0.50 per huikang
- `examples_per_puzzle`: 3–5 sampled
- `operand_width_range`: 2–4 digits

Every generated puzzle is solver-verified (F2 returns exactly one consistent digit map). Reject otherwise.

| Property | Value |
|---|---|
| Dispatch | One sub-agent |
| Acceptance | (a) 10k puzzles generated, 100% solver-verified; (b) operator distribution matches quota within ±5%; (c) ≥50% have mixed-operator examples; (d) ≥99% have query-op-not-in-examples; (e) unit tests cover quota / mixed / OOD enforcement |
| Output | `data/synth_v1.jsonl` (10k rows), `data/synth_v1_test.jsonl` (1k rows held out) |

### F5 — Eval harness (`cryptag/eval.py`)

Specialized eval for guess subset. Differs from `cryptarithm_plan/crypta/eval.py` only in: (a) default split is the 164 guess rows; (b) reports per-operator accuracy; (c) tracks format compliance and hallucinated-operator rate; (d) supports prompt-variation ensembling (multiple prompt templates → vote).

| Property | Value |
|---|---|
| Dispatch | One sub-agent |
| Acceptance | (a) Re-runs F0/F1 and matches their baseline numbers within ±1%; (b) per-operator accuracy reported as JSON; (c) Wilson 95% CI on overall accuracy; (d) supports `--backend vllm` and `--backend hf` and `--backend mock` (for tests) |
| CLI shape | `python -m cryptag.eval --split guess_test --model <id> --adapter <path|none> --backend vllm --prompt-template <name|none> --out runs/<exp>/eval.json` |

### F6 — Train/test split for guess subset (`cryptag/splits.py`)

Deterministic 70/15/15 split of the 164 guess rows into `guess_train`, `guess_val`, `guess_test`. Splits stratified by query-operator so every operator appears in all three subsets. Committed as `data/splits/guess_splits.json` (id lists, not full prompts).

| Property | Value |
|---|---|
| Dispatch | One sub-agent |
| Acceptance | (a) Stratified split tested (every op has ≥1 row in each subset); (b) deterministic given seed; (c) IDs committed; (d) test set never seen during training or HP search |

### F7 — Kaggle-aligned grader (reused)

Import `cryptarithm_plan/crypta/grader.py` read-only. Confirm it correctly extracts `\boxed{}`, falls back to last-numeric, and handles tolerant string vs numeric match. No new code; just a re-export with smoke test.

| Property | Value |
|---|---|
| Dispatch | Zero (just an import + smoke test in F5) |
| Acceptance | Grader-vs-Kaggle disagreement ≤1% on a 50-row hand-validated set |

### F8 — Non-guess regression monitor (`cryptag/regression_monitor.py`)

**Why this exists.** Our submission is a single LoRA adapter applied across the whole test set. If we SFT/RL only on guess data, we risk catastrophic forgetting on the high-accuracy non-guess categories. The math (see §10) shows that a 5pp regression on `numeral` (1576 puzzles, baseline 100%) costs ~79 puzzles, which would erase most of an 88pp guess lift (+145 puzzles on 164 rows).

Build a stratified held-in eval slice from non-guess categories:
- Sample 50 rows from each of: `numeral`, `gravity`, `unit_conversion`, `cipher`, `bit_manipulation`, `equation_numeric_deduce`, `equation_numeric_guess`, `cryptarithm_deduce` → 400 rows total.
- Stratify by current 30B baseline accuracy so the sample reflects the full distribution per category.
- This sample is **read-only**: never enters training data.

The monitor evaluates a model+adapter on this 400-row sample and returns per-category accuracy. Every Phase 1+ experiment runs this monitor as a secondary eval. Regression >5pp on any high-accuracy category (numeral, gravity, unit_conversion, cipher) is a stop condition.

| Property | Value |
|---|---|
| Dispatch | One sub-agent |
| Acceptance | (a) 400-row sample committed as `data/regression_monitor_sample.parquet`; (b) per-category baseline accuracy committed; (c) Wilson 95% CI reported per category; (d) running the monitor on the unmodified 4B (and unmodified 30B if eval-only budget allows) reproduces user-supplied baseline accuracies within ±3pp per category. |

### Phase 0 gate (REVISED post-EXP-F2-DEEP)

Cannot proceed to Phase 1 until:
- F0 + F1 baselines committed with eval JSONs.
- **F2 solver achieves ≥10% gold-match on real guess rows** (REVISED from ≥80% after EXP-F2-DEEP found the symbolic ceiling is ~12-15%). Solver_v2 with rule grammar already meets this with ~9-12%; minor tuning may close to 12%.
- F3 semantics documented + tested.
- F4 generator produces 10k verified puzzles. **Use rule grammar from EXP-F2-DEEP (the 12% we can solve) so synthetic puzzles are solver-verifiable.**
- F5 eval harness re-runs F0/F1 numbers.
- F6 splits committed.
- F8 regression-monitor baseline committed.
- All Phase 0 unit tests pass (`uv run pytest cryptarithm_guess_plan/tests/`).
- Phase 0 summary committed to `CRYPTARITHM_GUESS_LOG.md`.

---

## 5. Phase 1 — SFT axes (queued GPU)

Phase 1 has three axes with a partial dependency: **D requires the winning CoT from S; H requires the winning CoT × data mix from S+D**. The execution pattern is:

1. **Axis S runs first, sequentially through S0…S5.** This is the critical path.
2. As soon as **S1 (solver-trace teacher CoT)** lands and shows lift, the **D-axis orchestrator** can begin in parallel using S1 as the temporary "winning CoT" baseline. If a later S* experiment supersedes S1, the D-axis orchestrator notes it and either (a) keeps current D progress as best-effort (preferred — re-running D experiments is expensive) or (b) re-baselines D from the new S winner (only if the lift is >+5pp).
3. Once S declares a winner (axis closed or 6 experiments done), and **D1 lands** showing data-mix lift, the **H-axis orchestrator** can begin in parallel.
4. Effective parallelism: after the first ~3-4 days of Phase 1, all three axes are running concurrently with shared best-of-current baselines.

**Concurrency cap:** maximum 2 GPU training jobs simultaneously (each typically takes 3 of the 6 home-server GPUs).

All Phase 1 SFT runs use the existing `scripts/nemotron_sft_multigpu_balanced.py` infra (CCE, GC=hf, AdamW-fp32, bf16) with **fixed defaults**: `r=32 α=32 lr=5e-4 const adamw_fp32 target=all-linear`. (Submission cap is r≤32. We commit to r=32 throughout to avoid any rank-shrinking step at transfer time.)

### Axis S — CoT design (sequential within axis)

> "Huikang style" here means his CoT *principles* — deterministic, simple, coverage-checked, within length budget, tokenization-aware — NOT his cryptarithm reasoner (which he explicitly conceded didn't work). We apply principles to a new cryptarithm-guess-specific CoT generated by F2 solver.

| ID | Hypothesis | Pass criterion |
|---|---|---|
| S0 | Answer-only SFT (no CoT) on 10k synth lifts +5pp over F0 4B baseline | guess_val acc ≥ F0 + 5pp |
| S1 | Solver-trace teacher CoT (F2 reasoning trace verbatim) lifts +20pp over S0 | guess_val acc ≥ S0 + 20pp |
| S2 | Compact-CoT (S1 minus redundant constraint-propagation steps, p95 length ≤2000 tokens) holds within 2pp of S1 | guess_val acc ≥ S1 - 2pp AND p95 length ≤2000 |
| S3 | STaR rationalized CoT (rejection-sample model traces against F2 verifier, retain only correct rationales, retrain) lifts +5pp over best of S1/S2 | guess_val acc ≥ winner + 5pp |
| S4 | Constrained-vocab system prompt ("operators are exactly {...}") reduces hallucinated-op rate by ≥50% with no accuracy regression | hallucinated-op rate ↓50%, acc ≥ prev |
| S5 | SymbCoT-style explicit Z3-like trace (constraint listing → propagation → solution) lifts +5pp over best | guess_val acc ≥ winner + 5pp |

Stop conditions for axis S:
- Three consecutive experiments produce <+0.5pp lift → axis closed.
- Hallucinated-op rate >0.20 → mandatory S4 first.

### Axis D — Data mixture (sequential within axis)

Builds on the winning S CoT format.

| ID | Hypothesis | Pass criterion |
|---|---|---|
| D0 | 10k synthetic only, winning CoT → reference | establishes axis-D floor |
| D1 | 50k synthetic only lifts +5pp over D0 (with diminishing returns) | guess_val acc ≥ D0 + 5pp |
| D2 | Synthetic + `guess_train` (the 115 held-in real guess rows) mixed 90/10 lifts +5pp over D1 | guess_val acc ≥ D1 + 5pp |
| D3 | Operator-quota enforcement (no op >20% of training) closes per-operator gaps by ≥10pp on the bottom-3 operators | per-op delta, no regression |
| D4 | Curriculum (easy→hard by operand width × operator complexity) lifts +3pp at same total step count | guess_val acc ≥ D3 + 3pp |
| D5 | Augmentation (vary example count k ∈ {3,4,5}, shuffle examples) lifts +2pp on guess_val | acc lift, no holdout-seen regression |

Stop conditions for axis D:
- Three consecutive experiments produce <+0.5pp lift → axis closed.

### Axis H — LoRA HP (sequential within axis)

Builds on the winning S+D stack. Rank is fixed at 32 (submission cap; not swept).

| ID | Hypothesis | Pass criterion |
|---|---|---|
| H0 | Smaller-rank check: rank ∈ {8, 16} at α=rank — confirms r=32 isn't overkill (training-time GPU savings only; r=32 stays the submission default) | informational; pick smallest rank within 2pp of r=32 if competitive |
| H1 | Target-module sweep {all-linear, attn-only, mlp-only} at r=32 — find smallest module set within 2pp of all-linear | smallest module set for acc ≥ all-linear - 2pp |
| H2 | LR sweep {1e-4, 2e-4, 5e-4} × schedule {const, cosine} at r=32 + chosen modules | best config wins ≥+1pp |
| H3 | Dropout sweep {0.0, 0.05, 0.1} | best config wins ≥+0.5pp |

Phase 1 gate:
- Best S+D+H stack tested on `guess_test` (untouched until now).
- Lift over F0 baseline ≥ +30pp on guess_test, OR plateau declared (three axes each closed).

---

## 6. Phase 2 — RL/RLVR axis (gated)

Triggers only when Phase 1 stops producing >+0.5pp lifts. Uses GRPO with the F2 solver as the verifier.

| ID | Hypothesis | Pass criterion |
|---|---|---|
| R0 | GRPO with binary verifier (final answer match) on best SFT lifts +5pp on guess_val | guess_val acc ≥ best SFT + 5pp |
| R1 | Force-mixed groups (each GRPO group has ≥1 puzzle from the bottom-quartile by current policy's per-puzzle solve rate, so group variance stays non-zero) lifts +3pp over R0 | guess_val acc ≥ R0 + 3pp |
| R2 | Process reward (verify the intermediate digit-mapping in CoT, not just final answer) lifts +3pp over R1 | guess_val acc ≥ R1 + 3pp |
| R3 | Length penalty (reward ↑ when correct AND CoT shorter) reduces p95 CoT length by 30% with no acc regression | length ↓30%, acc ≥ prev |

Stop conditions: per-step KL >1.0 (policy collapse), or wall-clock >12h with <+2pp lift.

**RL pitfalls explicitly mitigated:**
- Per BeamPERL: **stop at intermediate checkpoint, not max reward**. Track the harmonic mean of (guess_val acc) and (F8 regression-monitor min-per-category acc relative to baseline) and early-stop on that. Both must move together — guess gains are worthless if numeral regresses below the puzzle-count-weighted break-even threshold.
- Per research doc §3.2: **force-mix OOD into GRPO groups** (R1) to prevent group-variance collapse.

---

## 7. Phase 3 — Inference-time axis (mostly CPU)

At submission, **temperature is forced to 0.0 and Best-of-N via sampling is dead**. The only diversity routes are:
1. **Prompt variation** (paraphrase the instruction, reorder examples, swap example positions) — produces different greedy outputs.
2. **Decoding scheme** (greedy vs contrastive search vs beam) — different but still deterministic per input.
3. **Internal CoT structure** (force the model to emit alternative-rule consideration before committing) — diversity inside the trace.

| ID | Hypothesis | Pass criterion |
|---|---|---|
| I0 | Prompt-variation ensemble at temp=0 (4 paraphrased instruction templates, majority vote on `\boxed{}` extract) lifts +3pp over single greedy | guess_test acc ≥ greedy + 3pp |
| I1 | System-prompt operator-vocabulary list reduces hallucinated-op rate by 50% with no acc regression | halluc rate ↓50%, acc ≥ prev |
| I2 | Few-shot in-context examples (k=2 similar puzzles retrieved by operator signature) lifts +3pp | acc lift |
| I3 | Output-format engineering (force "Reasoning: …\nAnswer: \boxed{…}") improves format-compliance to ≥0.99 with no acc regression | compliance ↑, acc ≥ prev |
| I4 | Contrastive search decoding lifts +2pp over greedy (still temp=0) | acc lift |
| I5 | "Self-critique" prompt (ask model to verify its own digit-mapping before committing) lifts +3pp | acc lift |

Phase 3 deliverable: a single inference recipe (system prompt + user-message format + decoding params) that compounds with the SFT+RL adapter.

---

## 8. Phase 4 — Combine + 30B transfer

(C0 rank-32 re-validation step removed — all experiments run at r=32 from the start, no rank-shrinking needed.)

### C1 — Greedy stack combination

Build the final 4B recipe: best CoT (axis S winner) × best data mix (axis D winner) × best HP (axis H winner) × best RL checkpoint (axis R winner) × best inference recipe (axis I winner).

If any combination breaks (e.g., RL checkpoint trained with old CoT incompatible with new inference recipe), the orchestrator runs a "compatibility patch" SFT (~1 epoch refresh) to align them.

### C2 — 30B reproduction

Apply the recipe to 30B using `scripts/nemotron_sft_multigpu_balanced.py`. Starting HPs: the 4B winner; expected adjustment direction is lr ÷ 2 to 4 (per existing SFT HP search guidance).

Pre-flight checks:
- Tokenizer parity confirmed (same family).
- Prompt template parity confirmed.
- LoRA target modules valid on 30B-A3B-BF16 (the MoE variant).

### C3 — Final 30B eval

Run `cryptag/eval.py --backend vllm --model 30B --adapter <final>` on full 164 guess rows. This is the deliverable.

Top-3 known regression causes (from existing spec §8): tokenizer drift, prompt template drift, LoRA target-module mismatch. Check each before retraining.

### C4 — Submission packaging

Match Kaggle `submission.zip` contract: `adapter_config.json` + `adapter_model.safetensors` at zip root. Validate via the existing `ADAPTER_VALIDATE_SUBMIT.md` checklist.

---

## 9. Process

### 9.1 Sub-agent dispatch

Within a phase, independent units of work are dispatched as parallel sub-agents via the `Agent` tool. Each sub-agent receives a **self-contained prompt** including:

- The phase/axis ID and exact experiment ID (e.g., `Phase 1 / S1`)
- Hypothesis verbatim from this spec
- Pass criterion verbatim
- Files to read (e.g., `cryptag/solver.py`, `data/synth_v1.jsonl`)
- Files to write (e.g., `runs/exp-s1/{config.json, eval.json, adapter.tar.gz}`)
- GPU budget (e.g., "≤4 GPU-hours; if exceeded, halt and report")
- Deliverable: append a log entry to `CRYPTARITHM_GUESS_LOG.md` + return a one-paragraph summary

Recommended `subagent_type` per task:
- Phase 0 code tasks (F2, F3, F4, F5): `general-purpose`
- Research/profile tasks (F3 op semantics, S0 baseline analysis): `general-purpose` or `Explore`
- Phase 1+ training orchestrators: `general-purpose`
- Code reviews of solver, synth, eval: `compound-engineering:ce-correctness-reviewer` + `compound-engineering:ce-testing-reviewer`

### 9.2 GPU queue mechanism

Mirrors `cryptarithm_plan/queue/`. Layout:

```
cryptarithm_guess_plan/queue/
├── pending/      # awaiting user approval
├── approved/     # user said yes; orchestrator may dispatch
├── done/         # job completed; pointer to runs/<exp-id>/
└── rejected/     # user said no with rationale in the markdown file
```

Each job is a markdown file (e.g., `JOB-S01-cot-teacher.md`) with:

```markdown
---
job_id: JOB-S01-cot-teacher
exp_id: S1
phase: 1
axis: S
status: pending  # or approved/done/rejected
created: 2026-05-16T10:00:00Z
gpu_request: 3x5090, ~6h
estimated_cost_gpu_hours: 18
---

## Hypothesis
Solver-trace teacher CoT lifts +20pp over S0.

## Setup
- Model: nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8
- Data: data/synth_v1.jsonl (10k rows) + CoT generated by cryptag/solver.py
- LoRA: r=32, α=32, target=all-linear, dropout=0.0
- Optimizer: AdamW-fp32, lr=5e-4 const, warmup=2%, wd=0.0
- Steps: 800, batch=4 (grad-accum 4 × bs=1)
- Eval: guess_val every 100 steps; best-checkpoint by eval acc

## Pass criterion
guess_val acc ≥ S0 + 20pp

## Required approvals
- Karandeep moves this file from pending/ to approved/
- (If rejected, moves to rejected/ with a `## Rejection rationale` section appended)

## On approval
Orchestrator sub-agent picks up; dispatches training; on completion moves to done/ and appends
`## Result` section with eval JSON pointer.
```

The orchestrator never auto-dispatches. The user is the gate.

### 9.3 Append-only experiments log

`cryptarithm_guess_plan/CRYPTARITHM_GUESS_LOG.md`. One entry per experiment. Template matches `cryptarithm_plan/CRYPTARITHM_LOG.md` for cross-workstream consistency.

```markdown
## EXP-S1 — Solver-trace teacher CoT — 2026-05-18 14:32 UTC

**Hypothesis:** S1 — Solver-trace teacher CoT lifts +20pp over S0.

**Setup:** [model, LoRA, optimizer, data, steps — verbatim from JOB manifest]

**GPU:** [actual wall-clock + hardware]

**Result:**
- guess_val accuracy: 0.42 (vs S0 0.18, +24pp ✅)
- guess_val per-op: {+: 0.55, -: 0.50, *: 0.40, ..., <: 0.20, >: 0.18}
- guess_test accuracy: deferred to Phase 1 gate
- CoT p95 length: 1840 tokens
- Hallucinated-op rate: 0.06
- Format compliance: 0.97

**Decision:** Carry to D-axis. Tentative — S2/S3 may invalidate.

**Artifacts:** runs/exp-s1/{adapter, config.json, train.log, metrics.csv, eval.json}

**Next:** S2 (compact-CoT variant).
```

### 9.4 Parallelism rules

- **Phase 0:** All 7 foundation tasks dispatchable in parallel. No GPU.
- **Phase 1:** Three axes (S, D, H) run in parallel via three orchestrator sub-agents. Within an axis, experiments are sequential (one informs the next).
- **Phase 2-4:** Sequential (each depends on the prior phase's winner).
- **Hard limit:** Maximum 4 concurrent sub-agents at any time (matches home-server GPU count for headroom).
- **Hard limit:** Maximum 2 concurrent GPU-using jobs at any time (each takes 3 of the 6 GPUs typically).

### 9.5 GPU approval policy (per user instruction 2026-05-15)

**All training jobs go through the queue.** This initiative is NOT under the "autonomous GPU usage" authorization that applies to `cryptarithm_plan/`. Specifically:

- Sub-agents may NOT auto-dispatch GPU training.
- Sub-agents WRITE the manifest into `queue/pending/` and STOP.
- User reviews, moves to `approved/` or `rejected/`.
- Orchestrator (separate sub-agent or main session) picks up approved jobs and dispatches.
- Eval-only GPU jobs (≤30 min, no training) are exempt — those can be dispatched directly with a single-line notification to the user.

---

## 10. Success metric & stop conditions

**Primary metric.** `guess_test` accuracy on 4B (greedy decoding, temp 0.0, `\boxed{}` extraction, Kaggle-aligned grader).

**Secondary metrics.** Per-operator accuracy, format compliance, hallucinated-op rate, p95 CoT length.

**Project stop conditions:**
1. `guess_test` ≥ 0.95 on 4B → declare 4B success, proceed to Phase 4 transfer.
2. All four axes (S, D, H, R) exhausted with marginal lift <+0.5pp AND `guess_test` <0.95 → declare diminishing returns, transfer best-so-far to 30B.
3. Wall-clock past 2026-06-08 with diminishing returns → freeze 4B winner, focus on 30B transfer + submission packaging only.
4. Explicit user "stop".

**Per-axis stop conditions:**
- Three consecutive experiments produce <+0.5pp lift on guess_val → axis closed.
- An experiment regresses >−3pp vs prior best on guess_val → investigate before continuing.
- Hallucinated-op rate climbs >0.20 → mandatory constrained-vocab follow-up (S4 or I1) before any other experiment in this axis.
- GPU budget for axis exceeds 30 hours total → user notification + go/no-go.
- **Non-guess regression** on F8 monitor: any high-accuracy category (numeral, gravity, unit_conversion, cipher) drops >5pp from baseline → HALT entire phase; re-evaluate the recipe (likely need to mix non-guess data into training or adjust LoRA targets). Borderline categories (bit_manipulation, equation_numeric_deduce): drop >10pp → same halt.

**Puzzle-count-weighted break-even table** (used to decide whether a regression is tolerable vs a guess lift):

| Category | Test rows | Baseline acc | 1pp regression = puzzles lost |
|---|---|---|---|
| numeral | 1576 | 100.00% | 15.76 |
| gravity | 1597 | 99.87% | 15.97 |
| unit_conversion | 1594 | 99.75% | 15.94 |
| cipher | 1576 | 99.43% | 15.76 |
| bit_manipulation | 1602 | 87.77% | 16.02 |
| equation_numeric_deduce | 596 | 90.77% | 5.96 |
| cryptarithm_deduce | 659 | 8.19% | 6.59 |
| equation_numeric_guess | 136 | 16.18% | 1.36 |
| **cryptarithm_guess (target)** | **164** | **6.71%** | **+1.64 per 1pp lift** |

To break even on a +88pp guess lift (+145 puzzles), the SUM of `(regression_pp × test_rows / 100)` across all other categories must stay under 145. This translates to: **average regression across all 8 other categories must be ≤1.7pp; spikes >5pp on any single high-accuracy category are veto-level.**

---

## 11. 4B → 30B transfer

After C1 declares the 4B winner:

1. **30B reproduction** (C2). Use `scripts/nemotron_sft_multigpu_balanced.py` with the winning 4B HP. Same r=32 α=32 (no rank shrink needed). Expected LR adjustment: ÷ 2 to 4 (smaller-model lr translates to lower for larger model). Train for the same wall-clock or step count as the winning 4B run.
2. **30B eval** (C3). Run `cryptag/eval.py --backend vllm` on 30B + adapter against full 164 `cryptarithm_guess` rows.
3. **Debug if regress**. Top-3 known causes: tokenizer drift (check `tokenizer.json` SHA matches 4B family), prompt template drift, LoRA target-module mismatch (30B MoE has different module names; verify with `peft.PeftModel.get_target_modules` parity).
4. **Adapter packaging** (C4). Match Kaggle `submission.zip` contract (`adapter_config.json` + `adapter_model.safetensors` at zip root). Validate via `ADAPTER_VALIDATE_SUBMIT.md`.

---

## 12. Risk register

| Risk | Manifestation | Probability | Mitigation |
|---|---|---|---|
| F2 solver coverage <80% | Phase 0 gate fails | Medium | Operator-semantics resolver (F3) runs in parallel; iterate on F2 with empirical evidence; fallback to per-puzzle Z3 with broader operator search |
| 4B↔30B transfer breaks | Recipe regresses on 30B | High (1 prior known case) | F1 baseline confirms 30B accessibility early; C2 includes mini-HP sub-sweep before declaring transfer-failed |
| Synthetic data distribution mismatch | High synth-val acc, low guess_test acc | Medium | D2 mixes real guess_train; report both metrics |
| Hallucinated operators in CoT | Model invents "modulo", "XOR" not in puzzle | Medium | S4 + I1 constrained vocab; rejection-sample during training |
| Mixed-operator parsing bugs | F2 produces wrong digit maps | Medium | Synth test set (F4) with controlled ground truth; unit tests cover each operator x each mixed combination |
| `<` / `>` semantics wrong | Phase 0 F3 picks wrong meaning | Medium | F3 acceptance ≥0.95 consistency; if max consistency for `<` is <0.80, escalate to user with empirical evidence |
| CoT exceeds 7680 cap at inference | Truncated mid-trace, no `\boxed{}` | Low | S2 compact-CoT enforces p95 ≤2000; hard cap during training; reject training samples >6500 tokens |
| GRPO signal collapse | Group reward variance → 0 on easy puzzles | Medium | R1 force-mixed groups; R3 length penalty diversifies reward |
| OOM during 4B SFT with new CoT | Sequence too long for batch size | Low | CCE + GC=hf handles up to MAX_SEQ=16000 per existing infra |
| 30B HP doesn't match 4B winning HP | Different optimal LR/rank | Medium | C2 mini-sub-sweep; budget 2-3 30B short runs before declaring final |
| Submission packaging mismatch | Kaggle rejects zip | Low | C4 explicit validation against `ADAPTER_VALIDATE_SUBMIT.md` |
| User unavailable for queue approval | Pipeline stalls | Medium | Eval-only jobs are exempt and continue; Phase 0 (no GPU) continues; document and notify |

---

## 13. Open questions deferred for execution

- **OP1.** `<` and `>` semantics — resolved in F3.
- **OP2.** Is the result-reverse transform per-puzzle or always one-direction? Resolve via F2 (try both, accept consistent).
- **OP3.** Does the train.csv contain cryptarithm puzzles beyond the 164 categorized as `cryptarithm_guess`? (train.csv has 9500 rows total; 164 is one category. The other ~9336 are deduce + other categories.) — confirmed: no additional guess data in train.csv beyond the 164.
- **OP4.** Should the orchestrator sub-agent for Phase 1 axes have authority to fire eval-only GPU jobs without approval, or always queue? — current spec says eval-only (≤30min) is exempt; revisit if too slow.
- **OP5.** Whether to include `huikang-upstream/` reasoner code as a teacher signal — defer to S3 (STaR). Likely no; huikang explicitly conceded cryptarithm CoT doesn't work.

---

## 14. Glossary

- **Cryptarithm guess (this initiative):** The query operator did NOT appear in the example equations. Otherwise the puzzle is a standard digit-substitution cipher. NOT abstention-required; the answer is deterministic.
- **Mixed-operator examples:** A puzzle's example block uses ≥2 different operator chars. Common in real guess puzzles (~50%).
- **Digit-symbol bijection:** Mapping from puzzle symbols (printable non-operator chars) to digits 0..9, unique per puzzle.
- **Result-reverse:** Optional per-puzzle transform where the computed result digits are reversed before symbol-encoding. Observed in ~50% of cryptarithm puzzles per huikang.
- **Hallucinated operator:** Model emits an operator name or symbol in its CoT that is not present in the puzzle's example equations or in the standard grammar.
- **Format compliance:** Model output contains exactly one `\boxed{…}` whose extracted contents pass the Kaggle grader.
- **CCE / GC=hf / AdamW-fp32:** Cut Cross-Entropy fused loss / HuggingFace gradient checkpointing / AdamW with fp32 master weights — the existing SFT infra defaults.
- **GRPO:** Group Relative Policy Optimization — DeepSeek-R1's RL algorithm using group-relative advantages.
- **STaR:** Self-Taught Reasoner — train on model's own correct rationales (rejection-sampled against verifier).
- **SymbCoT:** Symbolic-aided Chain-of-Thought — explicit constraint listing + propagation in the trace.
- **RLVR:** Reinforcement Learning with Verifiable Rewards — RL where reward is from a deterministic checker (here F2 solver).
- **Phase 0 gate / Phase 1 gate:** Hard requirements that must be met before any work in the next phase fires. Documented in §4 and §5.
