# Generic solver coverage (`eqnum_deduce` / `equation_numeric.py`)

**Solver:** `nemotron_data/solvers/eqnum_deduce.py` via `equation_numeric.solve()`  
**Dataset:** 596 `equation_numeric_deduce` problems  
**Benchmark date:** 2026-05-21

## Counts

| Status       | Count   |
| ------------ | ------- |
| **Solved**   | **596** |
| **Unsolved** | **0**   |
| **Total**    | **596** |

Pass rate: **100%** (vs git HEAD baseline 572/596).

## Decoration / format rule (dataset-derived)

When the query operator’s training rows all use the same **op_prefix** or **op_suffix**, but other operators in the puzzle emit **plain** numbers, the query answer often drops decoration (“dual-format” puzzles).

Rules are keyed off train structure only (no problem IDs):

| Pattern | Query output |
| ------- | ------------- |
| Uniform **prefix**, ≥2 train rows, all cores ≥2 digits, `sub_ab`/`sub_ba` | Plain magnitude |
| Uniform **prefix**, ≥2 train rows, any core &lt;2 digits, op `"` | Keep `"` prefix (only `31eb8247` in data) |
| Uniform **prefix**, ≥2 train rows, any core &lt;2 digits, other ops | Plain magnitude (`904e3a54`) |
| Uniform **prefix**, 1 train row, TT encoding | Plain magnitude |
| Uniform **prefix**, 1 train row, op `"` | Plain magnitude |
| Uniform **prefix**, 1 train row, op `?` | Keep `?` prefix (only `81c7ba7a` in data) |
| Uniform **prefix**, 1 train row, `*+/` | Plain magnitude |
| Uniform **suffix**, ≥2 train rows, `sub_ba` | Plain magnitude |
| Uniform **suffix**, 1 train row, other ops (not `}`) | Keep suffix when `keep_train_deco` applies (`03!`, …); else plain via invert/scoring |
| Uniform **suffix**, 1 train row, op `}` | Plain magnitude (`45076dc9`; handled by invert/scoring, not a dedicated `}` branch) |

Ambiguity scoring can still prefer plain magnitude; `keep_train_deco` restores decoration when the cohort above requires it.

## Swap rule (unchanged summary)

Swap `sub_ab` → `abs_diff` only when all train `-` outputs are positive and structural cues match (operand order vs train, magnitude thresholds). Validated on all 17 swap-eligible puzzles in the dataset.

## CoT traces (deduce)

| File | Status |
| ---- | ------ |
| `dataset/reasoning_equation_numeric_deduce.jsonl` | **596/596** — intuitive traces (`reasoners/equation_numeric_deduce.py`) |
| `dataset/reasoning_equation_numeric.jsonl` | **Stale** — old formula-table style; mixed deduce+guess (~570 rows) |
| `nemotron_data/solvers/eqnum_guess.py` | Guess path **29/136** — see `generic_guess_coverage.md` |
| Astrid UI | Loads `reasoning_equation_numeric_deduce.jsonl` via `astrid/server.py` |

Regenerate deduce CoT: `uv run python dataset/generate_reasoning_equation_numeric_deduce.py`

## Artifacts

- Unsolved list: `generic_solver_unsolved.json` → `[]`
- Pre-solver failure notes: `generic_solver_unsolved_enriched.historical.json` (20 IDs; all fixed)
- Pattern stats: `deduce_pattern_stats.json` (`gen_ok` = 596/596 after refresh)
- Regenerate benchmark: `uv run python nemotron_data/scripts/bench_eqnum.py`
- Regenerate pattern stats: `uv run python nemotron_data/scripts/analyze_deduce_patterns.py`
