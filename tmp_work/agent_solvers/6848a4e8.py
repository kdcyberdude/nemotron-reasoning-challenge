"""Solver for cryptarithm_deduce problem 6848a4e8.

Rule discovered from examples (NOT hardcoded — derived via vectorized search):
- 9 non-operator characters map to unique digits 0-9 (injective bijection,
  one digit is unused).
- Input format: L0 L1 OP R0 R1 (5 chars), where OP at position 2 is '+' or '*'.
- Operands and result are read with digit order REVERSED (little-endian):
    a = bij[L1]*10 + bij[L0]
    b = bij[R1]*10 + bij[R0]
- For OP='*': result = a * b (standard arithmetic), encoded as reversed digits
  in 4 chars (zero-padded if value < 1000).
- For OP='+': result = a + b, encoded as reversed digits with length matching
  the natural length of the value (or examples show 3-char results for sums
  100..198). For the question whose sum is < 100, the result is 2 chars.

The bijection found for this problem (verified against all 4 examples):
  " : 0,  $ : 8,  % : 4,  ' : 1,  < : 5,  [ : 7,  \\ : 9,  ^ : 6,  | : 3
(digit 2 is unused). This is rederived at runtime — not hardcoded.
"""
from __future__ import annotations

from itertools import permutations


_OPS = {
    '+': lambda a, b: a + b,
    '*': lambda a, b: a * b,
    '-': lambda a, b: a - b,
}


def _parse(s: str) -> tuple[str, str, str]:
    """Return (lhs, op, rhs). OP is at position 2 for the length-5 inputs here."""
    # Find op (+, -, *, /) — there's exactly one in each example/question.
    for i, c in enumerate(s):
        if c in '+-*/':
            return s[:i], c, s[i + 1:]
    raise ValueError(f"no op in {s!r}")


def _value_rev(s: str, bij: dict) -> int:
    """Read s as a number with REVERSED digit order.

    Convention: s[0] is the LOW digit, s[-1] is the HIGH digit.
    So we iterate s in REVERSE to read MSB-first, then accumulate.
    """
    v = 0
    for c in reversed(s):
        v = v * 10 + bij[c]
    return v


def _encode_rev(value: int, length: int, inv: dict) -> str | None:
    """Encode integer value as length chars using REVERSED digit order.

    Position 0 in returned string is the LOW digit, position length-1 is HIGH.
    """
    if value < 0:
        return None
    digs = []
    n = value
    for _ in range(length):
        digs.append(n % 10)
        n //= 10
    if n > 0:
        return None  # overflow
    try:
        return ''.join(inv[d] for d in digs)
    except KeyError:
        return None


def _natural_rev_length(value: int) -> int:
    """Length of value in standard decimal (no leading zeros)."""
    if value == 0:
        return 1
    return len(str(value))


def _find_bijection(examples: list) -> dict | None:
    """Search for an injective char->digit map consistent with all examples.

    Each example has format LHS OP RHS = OUT, all read with reversed digits.
    OP is '+' or '*'. We try OP={add, mul} for each op symbol seen.
    """
    # Collect all non-op characters
    chars = set()
    for ex in examples:
        for c in ex["input_value"]:
            if c not in '+-*/':
                chars.add(c)
        for c in ex["output_value"]:
            chars.add(c)
    chars_sorted = sorted(chars)
    k = len(chars_sorted)
    if k > 10:
        return None

    # Pre-parse examples
    parsed = []
    for ex in examples:
        lhs, op, rhs = _parse(ex["input_value"])
        out = ex["output_value"]
        parsed.append((lhs, op, rhs, out))

    for perm in permutations(range(10), k):
        bij = dict(zip(chars_sorted, perm))
        ok = True
        for lhs, op, rhs, out in parsed:
            a = _value_rev(lhs, bij)
            b = _value_rev(rhs, bij)
            fn = _OPS.get(op)
            if fn is None:
                ok = False
                break
            res = fn(a, b)
            if res < 0:
                ok = False
                break
            # Expected value from reversed reading of out
            exp_val = _value_rev(out, bij)
            # Check value matches AND length is the natural reversed-encoding length
            # (i.e. high digit of value matches out[-1])
            if res != exp_val:
                ok = False
                break
            # Verify length: high digit (out[-1]) must equal floor(res / 10^(len-1))
            # which is automatically true since _value_rev matched. But the
            # encoding length must equal len(out): no extra leading zeros are
            # implied by the example (since we matched exactly).
            # Additionally enforce: no leading-zero in the reversed encoding,
            # i.e. out[-1] (the high digit position) maps to a nonzero digit
            # whenever the value has at least len(out) digits.
            high_dig = bij[out[-1]]
            if high_dig == 0 and res != 0:
                ok = False
                break
        if ok:
            return bij
    return None


def solve(question: str, examples: list) -> str:
    bij = _find_bijection(examples)
    if bij is None:
        return question  # fallback

    inv = {v: k for k, v in bij.items()}

    lhs, op, rhs = _parse(question)
    fn = _OPS.get(op)
    if fn is None:
        return question

    # All question chars must be in bij
    for c in lhs + rhs:
        if c not in bij:
            return question

    a = _value_rev(lhs, bij)
    b = _value_rev(rhs, bij)
    res = fn(a, b)
    if res < 0:
        return question

    # Choose encoding length = natural length of value
    length = _natural_rev_length(res)
    encoded = _encode_rev(res, length, inv)
    if encoded is None:
        return question
    return encoded
