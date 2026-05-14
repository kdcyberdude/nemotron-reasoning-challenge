"""Cryptarithm operator grammar — single source of truth.

Each Operator computes int → int. Operators may be wrapped with a
result_transform that reverses the digits of the result (matches huikang's
observation that ~50% of cryptarithm puzzles reverse the final result).
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable


def _reverse_int(n: int) -> int:
    sign = -1 if n < 0 else 1
    return sign * int(str(abs(n))[::-1])


def _concat(a: int, b: int) -> int:
    return int(str(a) + str(b))


def _reverse_concat(a: int, b: int) -> int:
    return int(str(b) + str(a))


def _digit_xor(a: int, b: int) -> int:
    sa, sb = str(a).zfill(max(len(str(a)), len(str(b)))), str(b).zfill(max(len(str(a)), len(str(b))))
    return int("".join(str(int(da) ^ int(db)) for da, db in zip(sa, sb)))


@dataclass(frozen=True)
class Operator:
    name: str
    arity: int
    _fn: Callable[..., int]
    result_transform: str = "none"  # 'none' | 'reverse'

    def compute(self, operands: list[int]) -> int:
        if len(operands) != self.arity:
            raise ValueError(f"{self.name} expects {self.arity} operands, got {len(operands)}")
        raw = self._fn(*operands)
        if self.result_transform == "reverse":
            return _reverse_int(raw)
        return raw


_BASE_OPS: list[tuple[str, int, Callable[..., int]]] = [
    ("add", 2, lambda a, b: a + b),
    ("sub", 2, lambda a, b: a - b),
    ("mul", 2, lambda a, b: a * b),
    ("floordiv", 2, lambda a, b: a // b if b != 0 else 0),
    ("mod", 2, lambda a, b: a % b if b != 0 else 0),
    ("abs_diff", 2, lambda a, b: abs(a - b)),
    ("concat", 2, _concat),
    ("reverse_concat", 2, _reverse_concat),
    ("digit_xor", 2, _digit_xor),
]


def _build_grammar() -> list[Operator]:
    ops: list[Operator] = []
    for name, arity, fn in _BASE_OPS:
        ops.append(Operator(name=name, arity=arity, _fn=fn, result_transform="none"))
        ops.append(Operator(name=f"{name}_reverse_result", arity=arity, _fn=fn, result_transform="reverse"))
    return ops


GRAMMAR: list[Operator] = _build_grammar()
_BY_NAME = {op.name: op for op in GRAMMAR}


def lookup(name: str) -> Operator:
    if name not in _BY_NAME:
        raise KeyError(f"Unknown operator {name!r}. Available: {sorted(_BY_NAME)}")
    return _BY_NAME[name]


def operator_names() -> list[str]:
    return [op.name for op in GRAMMAR]
