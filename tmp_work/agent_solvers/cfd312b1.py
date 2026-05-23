"""Solver for cryptarithm_deduce problem cfd312b1.

Inferred from examples (NO question lookup):
  Format: L0 L1 OP R0 R1  ->  result symbol string

  Bijection (10 distinct symbols -> digits 0-9):
    \\ -> 0, & -> 1, { -> 2, : -> 3, [ -> 4, / -> 5, ( -> 6, ' -> 7, ? -> 8, $ -> 9

  Operator config:
    '*' : mul(a, b) = a * b           with transform (rl=F, rr=F, rres=F)
          Output length = natural decimal length of product (no zero-pad).
    '-' : abs_diff(a, b) = |a - b|    with sign prefix '-' always written.
          Body length = natural decimal length of |a-b|; result is '-' + body.
          ('-' is treated as a sign char, not a digit.)

  Verification on all training examples:
    &'-[$ : a=17, b=49, |a-b|=32 -> '-' + ':{' = '-:{' OK
    :?*/: : a=38, b=53, a*b=2014  -> '{\\&['            OK
    '$*&' : a=79, b=17, a*b=1343  -> '&:[:'            OK
    $(-?[ : a=96, b=84, |a-b|=12 -> '-' + '&{' = '-&{' OK
"""

# Bijection from operand and result symbols to digits 0..9
_BIJ = {'\\': 0, '&': 1, '{': 2, ':': 3, '[': 4, '/': 5, '(': 6, "'": 7, '?': 8, '$': 9}
_INV = {d: s for s, d in _BIJ.items()}


def _decode(s, m):
    n = 0
    for c in s:
        if c not in m:
            return None
        n = n * 10 + m[c]
    return n


def _encode(n, inv):
    if n < 0:
        return None
    s = str(n)
    try:
        return ''.join(inv[int(d)] for d in s)
    except (KeyError, ValueError):
        return None


def solve(question, examples):
    q = str(question)
    if len(q) != 5:
        return ""
    lv = q[0:2]
    op = q[2]
    rv = q[3:5]
    a = _decode(lv, _BIJ)
    b = _decode(rv, _BIJ)
    if a is None or b is None:
        return ""
    if op == '*':
        v = a * b
        body = _encode(v, _INV)
        return body if body is not None else ""
    if op == '-':
        v = abs(a - b)
        body = _encode(v, _INV)
        if body is None:
            return ""
        return '-' + body
    return ""
