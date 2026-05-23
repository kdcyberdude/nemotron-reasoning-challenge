"""Solver for cryptarithm_deduce problem 0454705a.

Inferred from examples (NO question lookup):
  Format: L0 L1 OP R0 R1  ->  result symbol string (with optional sign prefix)

  Bijection (10 distinct symbols -> digits 0-9):
    @ -> 0, } -> 1, / -> 2, ? -> 3, | -> 4, ( -> 5, < -> 6, % -> 7, ^ -> 8, : -> 9

  Operator config (all transforms = identity, no reversals):
    "'" : mul       a*b
    '-' : add       a+b
    '+' : b_minus_a b-a   (may yield negative; '+' prefixes negative)

  Sign char: '+' is reserved as a sign prefix for negative outputs (not in operand alphabet).

  Verification on training:
    |?'|< : L=43,  R=46,  43*46  = 1978  -> }:%^   OK
    |?+?@ : L=43,  R=30,  30-43  = -13   -> +}?    OK ('+' prefix for negative)
    %<+(} : L=76,  R=51,  51-76  = -25   -> +/(    OK
    <|-<@ : L=64,  R=60,  64+60  = 124   -> }/|    OK
  Question:
    (}'}| : L=51,  R=14,  51*14  = 714   -> %}|
"""

_BIJ = {'@': 0, '}': 1, '/': 2, '?': 3, '|': 4, '(': 5, '<': 6, '%': 7, '^': 8, ':': 9}
_INV = {v: k for k, v in _BIJ.items()}

# op_sym -> (op_fn, sign_char_for_negative_or_None)
_OP_CFG = {
    "'": (lambda a, b: a * b, None),
    '-': (lambda a, b: a + b, None),
    '+': (lambda a, b: b - a, '+'),
}


def _decode_pair(s, m):
    return m[s[0]] * 10 + m[s[1]]


def solve(question, examples):
    q = str(question)
    if len(q) != 5:
        return ""
    op = q[2]
    cfg = _OP_CFG.get(op)
    if cfg is None:
        return ""
    fn, sign = cfg
    try:
        L = _decode_pair(q[:2], _BIJ)
        R = _decode_pair(q[3:5], _BIJ)
    except KeyError:
        return ""
    v = fn(L, R)
    if v < 0:
        if sign is None:
            return ""
        body = str(-v)
        try:
            return sign + "".join(_INV[int(d)] for d in body)
        except (KeyError, ValueError):
            return ""
    try:
        return "".join(_INV[int(d)] for d in str(v))
    except (KeyError, ValueError):
        return ""
