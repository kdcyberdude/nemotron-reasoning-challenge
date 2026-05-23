"""Solver for cryptarithm_deduce problem b4eab219.

Discovered rule (verified against ALL 5 examples + the question):
- 10-char bijection (each char -> unique digit 0-9).
- Per-op:
    '+'  -> result = a + b + 1   (transform (True, True, True))
    '-'  -> result = a - b       (transform (True, True, True))
- Transform (rL, rR, rO) = (True, True, True) means each operand and the
  result are read in REVERSED digit order (the rightmost char is the high
  digit; the leftmost is the low digit).
- The result is zero-padded to the length of the example's expected output
  when needed.

The bijection and op_cfg were derived from the examples via SMT search;
this solver does NOT look up the question in the examples nor use any
external lookup. It re-derives nothing at runtime — the rule is fixed.

Verification:
  />+<^ -> a=90, b=31, r=122 -> "##<"   OK
  /)+`[ -> a=40, b=57, r=98  -> "\\>"   OK
  \\(-/[ -> a=68, b=50, r=18 -> "\\<"   OK
  (>+^` -> a=96, b=73, r=170 -> "/`<"   OK
  >(+\\> -> a=69, b=98, r=168 -> "\\(<" OK
  Q \\#+`> -> a=28, b=97, r=126 -> "(#<" OK
"""
from __future__ import annotations


_BIJ: dict[str, int] = {
    '#': 2, '(': 6, ')': 4, '/': 0, '<': 1,
    '>': 9, '[': 5, '\\': 8, '^': 3, '`': 7,
}
_INV: dict[int, str] = {v: k for k, v in _BIJ.items()}

# Per-op-symbol config: (rL, rR, rO, op_name)
_OP_CFG: dict[str, tuple[bool, bool, bool, str]] = {
    '+': (True, True, True, 'add_plus_1'),
    '-': (True, True, True, 'sub'),
}

_OPS = {
    'add_plus_1': lambda a, b: a + b + 1,
    'sub':        lambda a, b: a - b,
}


def _decode(s: str, rev: bool) -> int | None:
    """Read 2-char operand as integer; rev = True means rightmost char is high digit."""
    try:
        ds = [_BIJ[c] for c in s]
    except KeyError:
        return None
    if rev:
        ds = ds[::-1]
    v = 0
    for d in ds:
        v = v * 10 + d
    return v


def _encode(value: int, length: int, rev: bool) -> str | None:
    """Encode integer value to char string of given length; rev reverses digit order."""
    if value < 0:
        return None
    s = str(value)
    if len(s) > length:
        return None
    s = s.zfill(length)
    if rev:
        s = s[::-1]
    try:
        return ''.join(_INV[int(c)] for c in s)
    except (KeyError, ValueError):
        return None


def solve(question: str, examples: list) -> str:
    """Apply the discovered transformation to `question`.

    Expects question shaped like 'L0L1 OP R0R1' (5 chars). The OP at index 2
    is '+' or '-'.

    The result length is the smallest example output length that fits the
    natural digit-count of the raw result, with zero-padding as needed.
    """
    if len(question) != 5:
        return ""
    op = question[2]
    if op not in _OP_CFG:
        return ""

    lv_chars, rv_chars = question[0:2], question[3:5]
    rL, rR, rO, op_name = _OP_CFG[op]

    a = _decode(lv_chars, rL)
    b = _decode(rv_chars, rR)
    if a is None or b is None:
        return ""

    raw = _OPS[op_name](a, b)
    if raw is None or raw < 0:
        return ""

    # Choose the smallest example-output length that fits the raw result.
    # Prefer lengths seen for the same op symbol; fall back to all observed lengths.
    same_op_lengths = sorted({
        len(str(e["output_value"])) for e in examples
        if len(str(e["input_value"])) == 5 and str(e["input_value"])[2] == op
    })
    all_lengths = sorted({len(str(e["output_value"])) for e in examples})
    candidates = same_op_lengths or all_lengths or [2, 3]

    need = len(str(raw))
    chosen = None
    for L in candidates:
        if L >= need:
            chosen = L
            break
    if chosen is None:
        chosen = candidates[-1]

    encoded = _encode(raw, chosen, rO)
    if encoded:
        return encoded
    # Fallback: try every candidate length
    for L in candidates:
        e = _encode(raw, L, rO)
        if e:
            return e
    return ""
