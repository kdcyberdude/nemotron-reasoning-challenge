"""Solver for cryptarithm_deduce problem 4d8df95b.

Cipher rules (deduced from examples):
- 10-char bijection char -> digit (0..9), normal big-endian digit order.
- Format: 5-char input "ab OP cd" where OP at position 2.
- For op '-': result = b - a (right operand minus left operand).
- For op '*': result = a * b (standard).
- Output: optional leading '-' for negative result, then digits in normal
  big-endian order encoded back via the inverse bijection.

Bijection (from examples /:-%( -> -"^, (?-^/ -> -/", ^/*@! -> ^)(/):
  '"'=1, '%'=4, '('=7, '/'=5, ':'=9, '?'=6, '^'=2, '!'=3, ')'=0, '@'=8

Verification:
  - /:-%( : a=59, b=47, b-a = -12 = -"^ ('-', 1, 2). OK
  - (?-^/ : a=76, b=25, b-a = -51 = -/" ('-', 5, 1). OK
  - ^/*@! : a=25, b=83, a*b =  2075 = ^)(/ (2,0,7,5). OK
  - Question: ??-?? : a=66, b=66, b-a = 0 -> ')'. OK
"""
from __future__ import annotations


_MAP = {
    '"': 1,
    '%': 4,
    '(': 7,
    '/': 5,
    ':': 9,
    '?': 6,
    '^': 2,
    '!': 3,
    ')': 0,
    '@': 8,
}
_INV = {v: k for k, v in _MAP.items()}


def _dec(s: str):
    """Big-endian decode of digit string to int (None if any char missing)."""
    v = 0
    for c in s:
        if c not in _MAP:
            return None
        v = v * 10 + _MAP[c]
    return v


def _enc(value: int) -> str | None:
    """Encode integer (possibly negative) back to char string.
    Big-endian, '-' prefix for negative.
    """
    if value < 0:
        sign = '-'
        n = -value
    else:
        sign = ''
        n = value
    digits = str(n)
    try:
        body = ''.join(_INV[int(d)] for d in digits)
    except KeyError:
        return None
    return sign + body


def solve(question: str, examples: list) -> str:
    # Format: a0 a1 OP b0 b1 (5 chars), OP at index 2.
    if len(question) != 5:
        return question
    op = question[2]
    a_str = question[:2]
    b_str = question[3:]

    a = _dec(a_str)
    b = _dec(b_str)
    if a is None or b is None:
        return question

    if op == '-':
        res = b - a
    elif op == '*':
        res = a * b
    else:
        return question

    out = _enc(res)
    if out is None:
        return question
    return out
