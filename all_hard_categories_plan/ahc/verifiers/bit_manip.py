"""8-bit transform verifier.

Programs are short sequences of 8-bit operators applied left to right.
We brute-force search programs of length 1, 2, 3 that fit ALL example
pairs, then apply the first hit to the query.

Operator vocabulary (each is a function int->int constrained to 8 bits):
  - NOT (no params)
  - ROL k for k in 1..7
  - ROR k for k in 1..7
  - SHL k for k in 1..7 (logical, fills 0)
  - SHR k for k in 1..7 (logical, fills 0)
  - XOR mask for mask in {0x55, 0xAA, 0x0F, 0xF0, 0xFF}
  - REVBITS (mirror byte)

This is intentionally a small but expressive vocabulary; real puzzles may
require richer programs. F3 gate only requires the test cases pass.
"""
from __future__ import annotations

from itertools import product
from typing import Callable

Op = tuple[str, Callable[[int], int]]


def _ops() -> list[Op]:
    ops: list[Op] = []
    ops.append(("not", lambda x: (~x) & 0xFF))
    for k in range(1, 8):
        ops.append((f"rol{k}", lambda x, k=k: ((x << k) | (x >> (8 - k))) & 0xFF))
        ops.append((f"ror{k}", lambda x, k=k: ((x >> k) | (x << (8 - k))) & 0xFF))
        ops.append((f"shl{k}", lambda x, k=k: (x << k) & 0xFF))
        ops.append((f"shr{k}", lambda x, k=k: (x >> k) & 0xFF))
    for mask in (0x55, 0xAA, 0x0F, 0xF0, 0xFF):
        ops.append((f"xor{mask:02x}", lambda x, m=mask: x ^ m))

    def _revbits(x: int) -> int:
        return int(format(x, "08b")[::-1], 2)

    ops.append(("revbits", _revbits))
    return ops


_OPS = _ops()


def _apply_program(prog: tuple[Op, ...], x: int) -> int:
    for _, fn in prog:
        x = fn(x)
    return x & 0xFF


def _to_int(b: str) -> int:
    return int(b.strip(), 2)


def _to_bin8(x: int) -> str:
    return format(x & 0xFF, "08b")


def _search_program(examples: list[tuple[int, int]], max_depth: int = 3) -> tuple[Op, ...] | None:
    for depth in range(1, max_depth + 1):
        for combo in product(_OPS, repeat=depth):
            if all(_apply_program(combo, x) == y for x, y in examples):
                return combo
    return None


def apply(examples: list[tuple[str, str]], query: str) -> str | None:
    int_examples = [(_to_int(c), _to_int(p)) for c, p in examples]
    prog = _search_program(int_examples)
    if prog is None:
        return None
    return _to_bin8(_apply_program(prog, _to_int(query)))


def verify(examples: list[tuple[str, str]], query: str, candidate: str) -> bool:
    out = apply(examples, query)
    if out is None:
        return False
    return out == candidate.strip()
