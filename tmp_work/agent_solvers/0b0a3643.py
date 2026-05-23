"""Solver for cryptarithm_deduce problem 0b0a3643.

Rule discovered from examples:
- All 8 non-operator characters map to unique digits 0-9 (bijection).
- Input format: L0 L1 OP R0 R1 (5 chars), where OP at position 2 is '+' or '-'.
- Operands are read in REVERSE digit order:
    a = bij[L1]*10 + bij[L0]
    b = bij[R1]*10 + bij[R0]
- Compute result = a OP b (standard arithmetic).
- Encode result back: if negative, prefix '-' and use abs value.
  Then write the digits in REVERSE (little-endian to big-endian flip).
- Leading-zero rule: in the original (non-reversed) string, the last char
  represents the high digit, so that char must not map to 0 when the number
  has more than one digit.
"""
from __future__ import annotations

from itertools import permutations


def _parse(inp: str) -> tuple[str, str, str]:
    """Return (a_str, op, b_str). OP is at position 2 for length-5 inputs."""
    op = inp[2]
    return inp[:2], op, inp[3:]


def _to_num_rev(s: str, bij: dict) -> int:
    """Read s with digits in REVERSE order (s[-1] is high digit)."""
    n = 0
    for c in reversed(s):
        n = n * 10 + bij[c]
    return n


def _find_bijection(examples: list) -> dict | None:
    """Find a bijection char -> digit (0-9) consistent with all examples.

    Examples encode equations: a OP b = res, where operands & result are
    read in reversed digit order. OP is '+' or '-' at position 2 of input.
    """
    # Gather digit chars (everything except operator symbols at pos 2)
    digit_chars: set[str] = set()
    for ex in examples:
        inp = ex["input_value"]
        out = ex["output_value"]
        a_str, op, b_str = _parse(inp)
        digit_chars |= set(a_str) | set(b_str)
        # Strip leading '-' from output for digit chars
        out_body = out[1:] if out and out[0] == '-' else out
        digit_chars |= set(out_body)
    digit_chars_sorted = sorted(digit_chars)
    if len(digit_chars_sorted) > 10:
        return None

    for perm in permutations(range(10), len(digit_chars_sorted)):
        bij = dict(zip(digit_chars_sorted, perm))
        ok = True
        for ex in examples:
            inp = ex["input_value"]
            out = ex["output_value"]
            a_str, op, b_str = _parse(inp)
            # No leading zero in reversed reading: a_str[-1] is the high digit
            if len(a_str) > 1 and bij[a_str[-1]] == 0:
                ok = False
                break
            if len(b_str) > 1 and bij[b_str[-1]] == 0:
                ok = False
                break
            a = _to_num_rev(a_str, bij)
            b = _to_num_rev(b_str, bij)
            if op == '+':
                res = a + b
            elif op == '-':
                res = a - b
            else:
                ok = False
                break
            # Parse output
            if out and out[0] == '-':
                sign = -1
                val_str = out[1:]
            else:
                sign = 1
                val_str = out
            if not val_str:
                ok = False
                break
            if len(val_str) > 1 and bij[val_str[-1]] == 0:
                ok = False
                break
            v_target = sign * _to_num_rev(val_str, bij)
            if res != v_target:
                ok = False
                break
        if ok:
            return bij
    return None


def _encode_rev(value: int, inv: dict) -> str | None:
    """Encode an integer value back to char string with reversed digits.

    Sign prefix '-' for negative. Body chars come from inv mapping
    digit -> char, with digit order REVERSED (low digit first).
    """
    if value < 0:
        sign = '-'
        n = -value
    else:
        sign = ''
        n = value
    digits = str(n)            # high to low (big-endian)
    digits_rev = digits[::-1]  # low to high (little-endian for output)
    try:
        body = ''.join(inv[int(d)] for d in digits_rev)
    except KeyError:
        return None
    return sign + body


def solve(question: str, examples: list) -> str:
    bij = _find_bijection(examples)
    if bij is None:
        # Fallback: return question unchanged (shouldn't happen with valid input)
        return question

    inv = {v: k for k, v in bij.items()}
    a_str, op, b_str = _parse(question)
    # Ensure question chars are in bij
    for c in a_str + b_str:
        if c not in bij:
            return question  # cannot solve
    a = _to_num_rev(a_str, bij)
    b = _to_num_rev(b_str, bij)
    if op == '+':
        res = a + b
    elif op == '-':
        res = a - b
    else:
        return question

    encoded = _encode_rev(res, inv)
    if encoded is None:
        return question
    return encoded
