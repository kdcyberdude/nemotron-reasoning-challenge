"""Solver for cryptarithm_deduce problem 02664ad5.

Inferred from examples (NO question lookup):
  Format: L0 L1 OP R0 R1  ->  result symbol string

  Bijection (10 distinct symbols -> digits 0-9):
    ! -> 9, # -> 8, ' -> 1, ( -> 3, ) -> 6, : -> 5, [ -> 4, ^ -> 0, ` -> 2, } -> 7

  Operator config:
    '-' : a_plus_2b(a, b) = a + 2*b   with transform (rl=F, rr=F, rres=T) i.e. reverse result digits
    '+' : avg_floor(a, b) = (a + b) // 2  with transform (rl=F, rr=F, rres=F)
  Output length = natural decimal length of v (no zfill)

  Verification:
    `[-^[: a=24, b=4,  a+2b = 32, reversed='23' -> `( OK
    :'-'): a=51, b=16, a+2b = 83, reversed='38' -> (# OK
    }#+'}: a=78, b=17, avg  = 47, plain    -> [} OK
    !}-(!: a=97, b=39, a+2b = 175, reversed='571' -> :}' OK
"""

# Hardcoded bijection and op_cfg inferred from training examples + structural search.
_BIJ = {'!': 9, '#': 8, "'": 1, '(': 3, ')': 6, ':': 5, '[': 4, '^': 0, '`': 2, '}': 7}
_INV = {d: s for s, d in _BIJ.items()}


def _decode(s, m, rl):
    d0 = m[s[0]]
    d1 = m[s[1]]
    if rl:
        d0, d1 = d1, d0
    return d0 * 10 + d1


def _a_plus_2b(a, b):
    return a + 2 * b


def _avg_floor(a, b):
    return (a + b) // 2


# (transform_rl, transform_rr, transform_rres, op_fn)
_OP_CFG = {
    '-': ((False, False, True), _a_plus_2b),
    '+': ((False, False, False), _avg_floor),
}


def solve(question, examples):
    q = str(question)
    if len(q) != 5:
        return ""
    L_str = q[:2]
    op_sym = q[2]
    R_str = q[3:]
    cfg = _OP_CFG.get(op_sym)
    if cfg is None:
        return ""
    (rl, rr, rres), fn = cfg
    try:
        L = _decode(L_str, _BIJ, rl)
        R = _decode(R_str, _BIJ, rr)
    except KeyError:
        return ""
    v = fn(L, R)
    if v is None or v < 0:
        return ""
    s = str(v)
    if rres:
        s = s[::-1]
    try:
        return "".join(_INV[int(d)] for d in s)
    except (KeyError, ValueError):
        return ""
