"""Operator semantics for cryptarithm_guess puzzles.

Each operator is a callable (int, int) -> int | None.
None means "this operator cannot apply to these operands"
(e.g., division by zero). Callers should treat None as "unsolvable under this op".

For ambiguous operator chars (<, >, |, &, ^), this module exposes the chosen
canonical semantics here PLUS candidate semantics in AMBIGUOUS_CANDIDATES for the F3
empirical resolver to evaluate.
"""
from __future__ import annotations
from typing import Callable, Optional


def _add(a: int, b: int) -> int:
    return a + b


def _sub(a: int, b: int) -> int:
    return a - b


def _mul(a: int, b: int) -> int:
    return a * b


def _floordiv(a: int, b: int) -> Optional[int]:
    return None if b == 0 else (a // b)


def _mod(a: int, b: int) -> Optional[int]:
    return None if b == 0 else (a % b)


def digit_op_factory(per_digit_fn: Callable[[int, int], int]) -> Callable[[int, int], int]:
    """Build a digit-wise operator. Operands are aligned by widening (left-pad with zeros)."""
    def f(a: int, b: int) -> int:
        sa, sb = str(a), str(b)
        w = max(len(sa), len(sb))
        sa = sa.zfill(w)
        sb = sb.zfill(w)
        result_digits = [str(per_digit_fn(int(x), int(y)) % 10) for x, y in zip(sa, sb)]
        return int("".join(result_digits)) if result_digits else 0
    return f


_digit_or = digit_op_factory(lambda x, y: x | y)
_digit_and = digit_op_factory(lambda x, y: x & y)
_digit_xor = digit_op_factory(lambda x, y: x ^ y)


# Canonical semantics for `<` and `>` — picked from the spec hypothesis
# (see op_semantics.md for rationale). The empirical resolver (Step 6) could
# not isolate a winner from real puzzles because:
#   (a) no real cryptarithm_guess puzzle uses ONLY `<` or `>` across its
#       example block (single-op evidence count: 0 / 164), and
#   (b) the mixed-op resolver returns 0 hits for all candidates, indicating
#       the puzzles either need a more powerful framing (e.g., per-puzzle
#       result-reverse transform — see huikang's note in spec §2.2) or the
#       semantics is none of the enumerated candidates.
# We default to less-than / greater-than compare (single-digit 0/1 output),
# the simplest binary→digit semantics. The Phase 1 F2 Z3 solver will treat
# `<` and `>` semantics as part of per-puzzle search (see plan brief Step 6:
# "F2 solver will treat the operator as part of the per-puzzle search").
def _lt(a: int, b: int) -> int:
    return 1 if a < b else 0


def _gt(a: int, b: int) -> int:
    return 1 if a > b else 0


OP_TABLE: dict[str, Callable[[int, int], Optional[int]]] = {
    "+": _add,
    "-": _sub,
    "*": _mul,
    "/": _floordiv,
    "%": _mod,
    "|": _digit_or,
    "&": _digit_and,
    "^": _digit_xor,
    "<": _lt,
    ">": _gt,
}


# Candidate semantics for ambiguous chars — exposed so F2 (per-puzzle search)
# can enumerate. Keep in sync with `scripts/resolve_op_semantics.py:CANDIDATES`.
AMBIGUOUS_CANDIDATES: dict[str, dict[str, Callable[[int, int], Optional[int]]]] = {
    "<": {
        "lt_compare": _lt,
        "shift_left_decimal": (
            lambda a, b: a * (10 ** b) if 0 <= b <= 9 else None
        ),
        "min": lambda a, b: min(a, b),
        "max": lambda a, b: max(a, b),
        "prepend": lambda a, b: int(f"{a}{b}"),
        "digit_lt": digit_op_factory(lambda x, y: 1 if x < y else 0),
    },
    ">": {
        "gt_compare": _gt,
        "shift_right_decimal": (
            lambda a, b: a // (10 ** b) if 0 <= b <= 9 else None
        ),
        "min": lambda a, b: min(a, b),
        "max": lambda a, b: max(a, b),
        "append_reverse": lambda a, b: int(f"{b}{a}"),
        "digit_gt": digit_op_factory(lambda x, y: 1 if x > y else 0),
    },
}
