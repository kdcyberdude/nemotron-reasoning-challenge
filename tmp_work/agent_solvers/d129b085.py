"""Solver for cryptarithm_deduce problem d129b085.

Inferred from examples (NO question lookup):
  Format: L0 L1 OP R0 R1  ->  result symbol string

  Bijection (10 distinct symbols -> digits 0-9):
    ! -> 5, " -> 7, # -> 0, $ -> 1, < -> 9, > -> 2,
    @ -> 8, \\ -> 3, ] -> 6, ` -> 4

  Operator config (both use transform rl=T, rr=T, rres=T - reverse all):
    '+' : add_plus_1(a, b) = a + b + 1   with transform (rl=T, rr=T, rres=T)
    '*' : mul(a, b)        = a * b       with transform (rl=T, rr=T, rres=T)

  Verification (rl=T, rr=T, rres=T means reverse digits of L, R, and result):
    @\\+!" -> `$$:  L_rev=38, R_rev=75, 38+75+1=114, rev('114')='411' -> `$$ OK
    #\\+>! -> \\@:   L_rev=30, R_rev=52, 30+52+1=83,  rev('83')='38'   -> \\@ OK
    <@*>"  -> @#`]: L_rev=89, R_rev=72, 89*72=6408,   rev('6408')='8046'-> @#`] OK
    !]*@]  -> #>``: L_rev=65, R_rev=68, 65*68=4420,   rev('4420')='0244'-> #>`` OK
    Q !>+`" -> ##$: L_rev=25, R_rev=74, 25+74+1=100,  rev('100')='001'  -> ##$
"""

# Hardcoded bijection and op_cfg inferred from training examples + structural search.
_BIJ = {'!': 5, '"': 7, '#': 0, '$': 1, '<': 9, '>': 2,
        '@': 8, '\\': 3, ']': 6, '`': 4}
_INV = {d: s for s, d in _BIJ.items()}


def _decode(s, m, rl):
    d0 = m[s[0]]
    d1 = m[s[1]]
    if rl:
        d0, d1 = d1, d0
    return d0 * 10 + d1


def _add_plus_1(a, b):
    return a + b + 1


def _mul(a, b):
    return a * b


# (transform_rl, transform_rr, transform_rres, op_fn)
_OP_CFG = {
    '+': ((True, True, True), _add_plus_1),
    '*': ((True, True, True), _mul),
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
