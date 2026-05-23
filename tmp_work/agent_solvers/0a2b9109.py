"""Solver for cryptarithm_deduce problem 0a2b9109.

Inferred from examples (NO question lookup):
  Format: L0 L1 OP R0 R1  ->  result symbol string

  Digits 10 chars + 3 op chars; result may carry literal '-' for negative.

  Bijection (10 digit symbols -> digits 0-9):
    '[' -> 0, '?' -> 1, ':' -> 2, '#' -> 3, '%' -> 4, '|' -> 5,
    '!' -> 6, '(' -> 7, '$' -> 8, '^' -> 9

  Op semantics on the two 2-digit operands a (chars 0..1) and b (chars 3..4):
    '+' (symbol '*'): a + b
    '-' (symbol '-'): a - b   (may be negative; '-' prefix in result)
    '*+1' (symbol ')'): a*b + 1

  Verification:
    |:*%(  : 52 + 47 = 99   -> ^^      OK
    #|-|#  : 35 - 53 = -18  -> -?$     OK
    ?%)|(  : 14*57+1 = 799  -> (^^     OK
    |?*(|  : 51 + 75 = 126  -> ?:!     OK
    Q  $[-^: : 80 - 92 = -12 -> -?:   (?: = 12)
"""

_BIJ = {
    '[': 0, '?': 1, ':': 2, '#': 3, '%': 4,
    '|': 5, '!': 6, '(': 7, '$': 8, '^': 9,
}
_INV = {d: s for s, d in _BIJ.items()}


def _decode_pair(c0, c1):
    return _BIJ[c0] * 10 + _BIJ[c1]


def _encode_nonneg(n):
    if n == 0:
        return _INV[0]
    s = ''
    while n > 0:
        s = _INV[n % 10] + s
        n //= 10
    return s


def _op_add(a, b):
    return a + b


def _op_sub(a, b):
    return a - b


def _op_mul_plus_one(a, b):
    return a * b + 1


_OP_CFG = {
    '*': _op_add,
    '-': _op_sub,
    ')': _op_mul_plus_one,
}


def solve(question, examples):
    q = str(question)
    if len(q) != 5:
        return ""
    op_sym = q[2]
    fn = _OP_CFG.get(op_sym)
    if fn is None:
        return ""
    try:
        a = _decode_pair(q[0], q[1])
        b = _decode_pair(q[3], q[4])
    except KeyError:
        return ""
    v = fn(a, b)
    if v < 0:
        return "-" + _encode_nonneg(-v)
    return _encode_nonneg(v)
