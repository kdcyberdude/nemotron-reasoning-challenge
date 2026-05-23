"""Solver for cryptarithm_deduce problem 8a1bdd48.

Rules inferred from examples (5 examples: 4 of '-', 1 of '*'):
- 9 distinct chars map bijectively to digits (one digit unused).
- Bijection: # 5, & 7, ? 0, @ 4, [ 3, \\ 2, ] 8, ` 1, | 6  (digit 9 unused).
- No transforms (rl=rr=rres=False) — operands read left-to-right.
- '-' op: standard subtraction (lv - rv). Negative results prefixed with '-'.
- '*' op: lv*rv + 1 (mul_plus_1).

Verified:
  '`?-#?' : 10 - 50 = -40        → '-@?' OK
  ']&*]]' : 87*88 + 1 = 7657      → '&|#&' OK
  '#]-]@' : 58 - 84 = -26         → '-\\|' OK
  '[|-&?' : 36 - 70 = -34         → '-[@' OK
  '\\]-`?' : 28 - 10 = 18         → '`]' OK
  Q '\\@*#[' : 24*53 + 1 = 1273   → '`\\&[' OK
"""
from __future__ import annotations


_BIJ = {'#': 5, '&': 7, '?': 0, '@': 4, '[': 3, '\\': 2, ']': 8, '`': 1, '|': 6}
_INV = {v: k for k, v in _BIJ.items()}


def _decode(s: str) -> int | None:
    v = 0
    for c in s:
        d = _BIJ.get(c)
        if d is None:
            return None
        v = v * 10 + d
    return v


def _encode(v: int) -> str | None:
    """Encode non-negative integer to chars using _INV. None if any digit missing."""
    if v < 0:
        return None
    s = str(v)
    out = []
    for c in s:
        ch = _INV.get(int(c))
        if ch is None:
            return None
        out.append(ch)
    return ''.join(out)


def solve(question: str, examples: list) -> str:
    if len(question) != 5:
        return ""
    lv_str, op, rv_str = question[:2], question[2], question[3:]
    lv = _decode(lv_str)
    rv = _decode(rv_str)
    if lv is None or rv is None:
        return ""
    if op == '-':
        raw = lv - rv
    elif op == '*':
        raw = lv * rv + 1
    else:
        return ""
    if raw < 0:
        body = _encode(-raw)
        if body is None:
            return ""
        return '-' + body
    body = _encode(raw)
    return body or ""
