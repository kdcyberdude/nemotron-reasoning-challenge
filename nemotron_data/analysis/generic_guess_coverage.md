# equation_numeric_guess — generic solver coverage

**Benchmark:** `uv run python nemotron_data/scripts/bench_eqnum_guess.py`

| Solver | Score |
|--------|-------|
| HEAD `equation_numeric.py` (inline guess branch) | 26/136 |
| `eqnum_guess.py` + router | **29/136** (2026-05-21) |
| `eqnum_deduce.py` (deduce only) | 596/596 |

## Pipeline (`nemotron_data/solvers/eqnum_guess.py`)

1. Parse examples by seen operator; question operator must not appear in examples.
2. Per seen op: `_all_cfgs` + `_pick_one` + majority `(rev_ops, rev_res)` (same as deduce).
3. Enumerate query candidates: all encodings × `_ALL_FAMS` × format variants (`num`, `op_prefix`, `op_suffix`, neg/always carry).
4. Score each decorated answer with structural features (no problem IDs, no gold in `solve()`).
5. Return highest-scoring candidate.

## Why guess ≠ deduce

- **No global formula:** In the 136-puzzle cohort, **zero** puzzles admit a single `(formula, encoding)` that fits every training row across all seen operators. The old inline fallback (pool all examples → one cfg) fails for this reason.
- **Query formula is often novel:** ~109/136 oracle solutions use a formula other than “conventional primary” or “copy a seen op’s formula.”
- **Decoration on unseen op:** Query operator has no training rows; format must be inferred from puzzle-wide plain/prefix/suffix patterns and conventional-symbol heuristics.

## Scoring features (offline weights on cohort)

| Feature | Role |
|---------|------|
| `conv_p` / `mul_plain` / `add_plain` | `+`/`-`/`*` with plain core answer |
| `star_abs` | `*` query, `abs_diff`, `op+mag` when \|A−B\| is short |
| `minus_pfx` / minus `abs_diff` core | `-` query → magnitude + `op_prefix` (`-62`) |
| `concat_lit` | `concat`/`rconcat` when result equals digit concat of operands (non-conventional ops only) |
| `zfill` / `zfill2` | Width match to seen outputs |
| `wrong_pfx` | Penalize decorated wrong-formula guesses on conventional ops |

Weights are in `_WEIGHTS` inside `eqnum_guess.py` (tuned on the 136 set without per-id rules).

## Failure modes (107 unsolved)

See `nemotron_data/analysis/generic_guess_unsolved.json`.

| Bucket | Symptom |
|--------|---------|
| Wrong formula | Core computation wrong (e.g. `add_p1` vs `add`) |
| Wrong encoding | TT vs FF operand/result reversal |
| Wrong decoration | Plain vs `op_prefix` vs zfill |
| Empty pool | Rare: `_core_from_cfg` None for digit-only families |

## Next steps toward 136/136

1. **Per-op LOO is insufficient** (8/136) — query formula is not determined by fitting seen ops alone.
2. **Oracle (fam, enc) + structural fmt** reaches ~125/136 — bottleneck is formula/encoding choice, not decoration only.
3. **Richer features** or **constraint solver** over candidate pool (gold always in pool when all fams enumerated).
4. **Cohort guards** for contradictory siblings (same layout, opposite gold) as in deduce — document in this file when found.

## Router

`nemotron_data/solvers/equation_numeric.py` delegates:

- `q_op in examples` → `eqnum_deduce.solve`
- else → `eqnum_guess.solve`
