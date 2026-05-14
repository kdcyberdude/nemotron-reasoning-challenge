"""Verifier — execute a DAG against demo pairs + binary parse/format helpers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

from bit_manipulation_plan.bitman.dag import DAG, execute


def parse_binary(s: str) -> int:
    s = s.strip().replace("_", "")
    assert len(s) == 8 and all(c in "01" for c in s), f"bad 8-bit string: {s!r}"
    return int(s, 2)


def format_binary(x: int) -> str:
    return format(x & 0xFF, "08b")


def binary_match(s: str, x: int) -> bool:
    return parse_binary(s) == (x & 0xFF)


@dataclass(frozen=True)
class VerifyResult:
    all_correct: bool
    errors: int
    first_failure: Optional[int]  # index of first failing demo (or None)


def verify_against_demos(dag: DAG, demos: Sequence[Tuple[int, int]]) -> VerifyResult:
    errors = 0
    first_failure: Optional[int] = None
    for i, (inp, expected) in enumerate(demos):
        out = execute(dag, inp)
        if out != (expected & 0xFF):
            errors += 1
            if first_failure is None:
                first_failure = i
    return VerifyResult(
        all_correct=(errors == 0),
        errors=errors,
        first_failure=first_failure,
    )
