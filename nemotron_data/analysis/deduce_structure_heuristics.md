# Equation numeric deduce: structure-level heuristics

Analysis of all 596 training puzzles. Oracle labels use gold only to **measure** `fmt_ans` in offline scripts, not at inference.

## Current status (2026-05-21)

| Artifact | Result |
| -------- | ------ |
| **`eqnum_deduce.solve`** | **596/596** |
| Git `HEAD` `equation_numeric.py` (deduce path) | 572/596 |
| Examples-only cfg + `fmt_ex` on query | 499/596 |
| Examples cfg + oracle `fmt_ans` | 517/596 |
| V2-style `fit_families_v2` alone | 239/596 |

**Canonical solver:** `nemotron_data/solvers/eqnum_deduce.py` (delegated from `equation_numeric.solve` when the question operator appears in examples).

**Removed:** 24 per-problem `equation_numeric_<id>.py` files (obsolete after generic solver reached 596/596).

Regenerate stats: `uv run python nemotron_data/scripts/analyze_deduce_patterns.py`  
Benchmark: `uv run python nemotron_data/scripts/bench_eqnum.py`

---

## Why a single generic solver was hard

Each puzzle is solvable from examples alone. Failures of the old monolithic solver came from **three coupled ambiguities**, not missing prompt information.

### 1. Formula ambiguity (largest gap)

Multiple `(rev_ops, rev_res, formula)` triples can fit every training row for an operator:

- `sub_ab` vs `abs_diff` when all training pairs have A ≥ B.
- `mod_ba` vs `abs_diff` for `/`.
- Digit formulas vs scalar `abs_diff`.

`build_solver_dataset.py` resolves this at embed time with `_gold_match`. At test time, `eqnum_deduce` uses operator-aware `_pick_one` priorities and cross-op majority vote on encoding.

### 2. Dual format: `fmt_ex` ≠ query format

~18% of puzzles (108/596) use different presentation on training vs query:

| Pattern | Inference rule (no gold) |
| ------- | ------------------------ |
| Decorated train, plain query | Uniform `op_prefix`/`op_suffix` on `q_op` + other ops plain → often plain magnitude on query |
| Plain train, decorated query | `abs_diff` + operand order + multi-op plain puzzle → add decoration |
| Mixed / cohort conflicts | Scoring (`_score_query_answer`, `_score_with_profile`) + narrow guards (`keep_train_deco`, sign guard, swap) |

### 3. Decoration is not “negative only”

Many puzzles use the operator as a **positive** marker (`*50`, `{11`). Detect **uniform** `op_prefix` / `op_suffix` over all training rows for that operator, not `any(...)`.

---

## `eqnum_deduce` pipeline (training-safe, no problem IDs)

1. Parse examples → `by_op[op] → [(sa, sb, output), …]`.
2. Per op: `_detect_fmt`, `_all_cfgs`, `_pick_one` (formula priorities for `/`, `#`, `'`, `"`, `-`, etc.).
3. Cross-op majority vote on `(rev_ops, rev_res)`; `_maybe_always_carry` for global prefix/suffix ops.
4. `_core_from_cfg` on query; minus-only `neg_abs_diff`; **`_should_swap_sub_to_abs`** when train `-` outputs are positive but `sub_ab` is negative on query.
5. **`_format_query`** — invert decoration when other ops are plain; operand-order rules for `abs_diff`.
6. If multiple cfgs fit: sign guard, `keep_train_deco` (structural exceptions for `"`, `?`, suffix), ambiguity scoring vs `default`.

**Dead code removed:** `op == "}"` single-row plain branch in `_format_query` (0 regressions); `puz.q_op != "}"` in `keep_train_deco` remains active.

---

## CoT / training traces

- **Use:** `nemotron_data/solvers/reasoners/equation_numeric_deduce.py` + `dataset/generate_reasoning_equation_numeric_deduce.py` → `dataset/reasoning_equation_numeric_deduce.jsonl` (596/596).
- **Do not use for deduce:** `reasoners/equation_numeric.py` (dumps full formula table; ~570 mixed deduce+guess rows in `reasoning_equation_numeric.jsonl`).
- **Astrid UI:** `reasoning_equation_numeric_deduce.jsonl` listed in `astrid/server.py`.

---

## Guess category (out of scope for this doc)

`equation_numeric_guess` (136 puzzles) uses `eqnum_guess.py` (structural candidate pool + scoring). **29/136** as of 2026-05-21 (`bench_eqnum_guess.py`). See `generic_guess_coverage.md`.

---

## Related files

| File | Role |
| ---- | ---- |
| `nemotron_data/solvers/eqnum_deduce.py` | Production deduce solver |
| `nemotron_data/solvers/equation_numeric.py` | Router + legacy guess branch |
| `nemotron_data/analysis/deduce_pattern_stats.json` | Per-puzzle stats (`gen_ok` refreshed with current solver) |
| `nemotron_data/analysis/generic_solver_coverage.md` | Decoration/swap rule table |
| `nemotron_data/analysis/generic_solver_unsolved_enriched.historical.json` | Pre-`eqnum_deduce` failure cohort notes |
| `nemotron_data/scripts/profile_eqnum_deduce.py` | Offline priors → `eqnum_deduce_profile.md` |
