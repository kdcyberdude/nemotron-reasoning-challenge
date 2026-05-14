"""Expanded candidate-family library for per-puzzle fitting.

Adds position-aware operations (digit-wise arithmetic, position swaps,
concat-then-arithmetic, etc.) to the base library from infer_operator_semantics.
"""
from __future__ import annotations

from typing import Callable

from equation_numeric_guess_plan.scripts.infer_operator_semantics import CANDIDATES as BASE


def _z2(x: str | int) -> str:
    return f"{int(x):02d}"


def _digits(x: str | int) -> tuple[int, int]:
    """Return (tens, units) of a 2-digit operand (or zero-padded)."""
    s = _z2(x)
    return int(s[0]), int(s[1])


def _to_str(x) -> str:
    return str(x)


EXTRA = {
    # Position-aware arithmetic — combine tens of one with units of other.
    "tens_a_units_b_concat": lambda a, b: _z2(a)[0] + _z2(b)[1],            # "64" "65" → "65"
    "tens_b_units_a_concat": lambda a, b: _z2(b)[0] + _z2(a)[1],
    "swap_digits_a":         lambda a, b: _z2(a)[::-1],
    "swap_digits_b":         lambda a, b: _z2(b)[::-1],

    # Concat-of-digit-pair sums / diffs
    "concat_tens_sums_units_diffs": lambda a, b: (
        f"{_digits(a)[0] + _digits(b)[0]}{abs(_digits(a)[1] - _digits(b)[1])}"
    ),
    "concat_tens_diffs_units_sums": lambda a, b: (
        f"{abs(_digits(a)[0] - _digits(b)[0])}{_digits(a)[1] + _digits(b)[1]}"
    ),

    # Digit products with concat
    "digit_products_concat": lambda a, b: (
        f"{_digits(a)[0] * _digits(b)[0]}{_digits(a)[1] * _digits(b)[1]}"
    ),
    "digit_products_concat_zpad": lambda a, b: (
        f"{_digits(a)[0] * _digits(b)[0]:02d}{_digits(a)[1] * _digits(b)[1]:02d}"
    ),

    # Cross products: a_t * b_u, a_u * b_t, concat
    "cross_products_concat": lambda a, b: (
        f"{_digits(a)[0] * _digits(b)[1]}{_digits(a)[1] * _digits(b)[0]}"
    ),
    "cross_products_sum":    lambda a, b: _to_str(
        _digits(a)[0] * _digits(b)[1] + _digits(a)[1] * _digits(b)[0]
    ),

    # Complement / nines-complement
    "nines_complement_a":    lambda a, b: _to_str(99 - int(a)),
    "nines_complement_b":    lambda a, b: _to_str(99 - int(b)),
    "nines_complement_sub":  lambda a, b: _to_str(int(a) - (99 - int(b))),

    # Signed differences (no abs)
    "signed_diff":           lambda a, b: _to_str(int(a) - int(b)),
    "signed_diff_rev":       lambda a, b: _to_str(int(b) - int(a)),

    # add + multiply combos
    "sum_then_mul":          lambda a, b: _to_str((int(a) + int(b)) * 2),
    "sum_squared":           lambda a, b: _to_str((int(a) + int(b)) ** 2),
    "diff_squared":          lambda a, b: _to_str((int(a) - int(b)) ** 2),
    "abs_diff_squared":      lambda a, b: _to_str(abs(int(a) - int(b)) ** 2),

    # Multiplication-based
    "a_times_units_of_b":    lambda a, b: _to_str(int(a) * _digits(b)[1]),
    "a_times_tens_of_b":     lambda a, b: _to_str(int(a) * _digits(b)[0]),
    "b_times_units_of_a":    lambda a, b: _to_str(int(b) * _digits(a)[1]),
    "b_times_tens_of_a":     lambda a, b: _to_str(int(b) * _digits(a)[0]),

    # Reverse-operand arithmetic
    "rev_a_plus_b":          lambda a, b: _to_str(int(_z2(a)[::-1]) + int(b)),
    "a_plus_rev_b":          lambda a, b: _to_str(int(a) + int(_z2(b)[::-1])),
    "rev_a_times_b":         lambda a, b: _to_str(int(_z2(a)[::-1]) * int(b)),

    # Concat-of-(a,b)-then-arithmetic
    "concat_int_minus_sum":  lambda a, b: _to_str(int(str(a) + str(b)) - int(a) - int(b)),

    # Single-digit at known positions
    "first_digit_of_sum":    lambda a, b: _to_str(int(a) + int(b))[0],
    "last_digit_of_sum":     lambda a, b: _to_str(int(a) + int(b))[-1],
    "last_digit_of_diff":    lambda a, b: _to_str(abs(int(a) - int(b)))[-1],

    # XOR / OR / AND on each digit, then concat
    "pairwise_or":           lambda a, b: "".join(
                                str(int(da) | int(db)) for da, db in zip(_z2(a), _z2(b))
                             ),
    "pairwise_and":          lambda a, b: "".join(
                                str(int(da) & int(db)) for da, db in zip(_z2(a), _z2(b))
                             ),
    "pairwise_sum_zpad":     lambda a, b: "".join(
                                f"{(int(da) + int(db)):d}" for da, db in zip(_z2(a), _z2(b))
                             ),
    "pairwise_mul":          lambda a, b: "".join(
                                f"{(int(da) * int(db)):d}" for da, db in zip(_z2(a), _z2(b))
                             ),
}

CANDIDATES = {**BASE, **EXTRA}
