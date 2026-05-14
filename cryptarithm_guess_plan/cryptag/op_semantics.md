# Operator Semantics Resolution — Phase 0 F3

This file documents the chosen semantics for each operator char observed in
`cryptarithm_guess` puzzles. Evidence (or lack thereof) comes from
`scripts/resolve_op_semantics.py`; full output in
`cryptag/op_semantics_resolution.log`.

## High-confidence (canonical arithmetic)

| Char | Semantics                                              | Evidence            |
|------|--------------------------------------------------------|---------------------|
| `+`  | integer addition                                       | universal arithmetic |
| `-`  | integer subtraction (signed)                           | universal arithmetic |
| `*`  | integer multiplication                                 | universal arithmetic |
| `/`  | integer floor division; returns `None` if divisor is 0 | universal arithmetic |
| `%`  | integer modulo;          returns `None` if divisor is 0 | universal arithmetic |

These five are unambiguous canonical Python integer operations (with `None`
sentinel for division by zero) and are pinned by 7 unit tests.

## Digit-wise (alignment by left-pad-zeros, output mod-10 per position)

| Char | Semantics                                                          | Evidence              |
|------|--------------------------------------------------------------------|-----------------------|
| `\|` | digit-wise OR  (per-position `0..9 \| 0..9`, then `mod 10`)         | 4 unit tests           |
| `&`  | digit-wise AND (per-position `0..9 & 0..9`, then `mod 10`)         | 4 unit tests           |
| `^`  | digit-wise XOR (per-position `0..9 ^ 0..9`, then `mod 10`)         | 4 unit tests           |

Implementation: `_digit_op_factory(per_digit_fn)` builds a callable that
zero-pads the shorter operand on the left, applies `per_digit_fn` per digit
pair, then forms the result as a decimal integer (the `mod 10` keeps each
position single-digit even when the per-digit op could overflow, e.g.
`9 + 9 = 18` if someone reused the factory for "digit-wise add"). This
matches the hypothesis in `spec.md §2.2` and the `_digit_xor` precedent in
`cryptarithm_plan/crypta/grammar.py`.

## Ambiguous (chosen by spec hypothesis — empirical resolution unavailable in Phase 0)

| Char | Chosen           | Hit rate (single-op) | Hit rate (mixed-op) | Runners-up                                                            |
|------|------------------|----------------------|----------------------|-----------------------------------------------------------------------|
| `<`  | `lt_compare` (`a < b ? 1 : 0`) | 0/0 (no puzzles) | 0/17 | `shift_left_decimal`, `min`, `max`, `prepend`, `digit_lt`            |
| `>`  | `gt_compare` (`a > b ? 1 : 0`) | 0/0 (no puzzles) | 0/25 | `shift_right_decimal`, `min`, `max`, `append_reverse`, `digit_gt`     |

### Why empirical resolution failed in Phase 0

The plan's Step 6 resolver filters to puzzles whose example blocks use ONLY
the ambiguous operator. In all 164 real `cryptarithm_guess` puzzles, **no
puzzle uses only `<` (or only `>`)** in its example block — every puzzle is
mixed-operator (typically 2–3 distinct operator chars per example block, per
`spec.md §2.1`). So the single-op consistency rate is 0/0 for both.

To salvage evidence, the resolver script also runs a **mixed-op mode** that
enumerates plausible (operator-position-per-example, candidate-semantics)
assignments and searches for a consistent digit-symbol bijection. This is
still inconclusive (0 hits across all 6 candidates per char) for two reasons:

1. **Result-reverse transform.** `cryptarithm_plan/crypta/grammar.py`
   observes that ~50% of cryptarithm puzzles reverse the final integer
   result. The mixed-op resolver does NOT enumerate the result-reverse
   transform, so puzzles using it are missed.

2. **Edge-position operators.** Some example lines have an OP_CHAR ONLY at
   the first or last position of the LHS, implying a non-standard operand
   structure (one operand is empty / unary semantics / different
   interpretation). The resolver allows edge positions but treats the empty
   side as `0`, which only matches certain semantics.

A full Z3-backed solver (Phase 1 F2 `cryptag/solver.py`) will treat the
ambiguous operator's semantics as part of per-puzzle search: enumerate
`AMBIGUOUS_CANDIDATES[char]` × optional `result-reverse` × digit bijections,
and accept whichever yields a unique consistent solution. That is the
correct place to firm-up the choice.

### Rationale for the Phase 0 default

Both `lt_compare` and `gt_compare` produce single-digit (0 or 1) outputs,
the simplest binary→digit semantics consistent with a cipher world where
every produced value is itself a digit (or short digit string). They are
also the first listed candidates in `spec.md §2.2`. If the eventual F2
resolution prefers a different candidate (e.g. `shift_left_decimal` for `<`,
or `append_reverse` for `>`), only `cryptag/op_semantics.py:OP_TABLE`
needs to be updated — `AMBIGUOUS_CANDIDATES` already exposes the full
candidate set for solver consumption.

### Re-running the resolver

```bash
cd /Users/kd/Desktop/proj/kaggle/nemotron
uv run python cryptarithm_guess_plan/scripts/resolve_op_semantics.py \
    2>&1 | tee cryptarithm_guess_plan/cryptag/op_semantics_resolution.log
```

Runtime: ~3.5 s. Output captured at
`cryptarithm_guess_plan/cryptag/op_semantics_resolution.log`.

## Acceptance status

- All 10 operator chars (`+ - * / % | & ^ < >`) have documented semantics in
  `op_semantics.py:OP_TABLE`.
- 15 unit tests pin the semantics; `uv run pytest cryptarithm_guess_plan/tests/test_op_semantics.py` is green.
- Ambiguous `<` and `>` semantics resolved by spec hypothesis (single-op
  empirical evidence: 0 / 0; mixed-op: 0 / 17 and 0 / 25 for all candidates).
- Per the plan brief Step 7 note: "If the chosen semantics has < 80 % hit
  rate, F2 solver will treat the operator as part of the per-puzzle search".
  That branch is taken — F2 will enumerate candidates per puzzle via
  `AMBIGUOUS_CANDIDATES`.
