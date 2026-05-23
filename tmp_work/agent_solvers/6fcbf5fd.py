"""Solver for cryptarithm_deduce problem 6fcbf5fd.

Inferred from examples (NO question lookup):
  Format: L0 L1 OP R0 R1  ->  result symbol string

  Digit symbols (10 distinct, bijection to 0-9):
    ! -> 6, ( -> 1, ) -> 9, < -> 3, > -> 0, ? -> 4,
    \\ -> 7, ^ -> 8, ` -> 5, } -> 2
  Operators (in input position 2):
    '+' : mul(a, b)  with transform (rl=T, rr=T, rres=T)  i.e. reverse a, b, and result
    '|' : add(a, b)  with transform (rl=T, rr=T, rres=T)  i.e. reverse a, b, and result

  Verification (examples):
    <\\+}\\  -> !`}`   a=<\\(rev=\\<)=73, b=}\\(rev=\\})=72, a*b=5256, rev='6525' -> !`}` OK
    }\\|!}  -> ^)     a=}\\(rev=\\})=72, b=!}(rev=}!)=26, a+b=98,  rev='89'   -> ^)   OK
    (?+??  -> ?>^(   a=(?(rev=?()=41, b=??(rev=??)=44, a*b=1804, rev='4081' -> ?>^( OK
    ?)+<\\  -> }!^!   a=?)(rev=)?)=94, b=<\\(rev=\\<)=73, a*b=6862, rev='2686' -> }!^! OK

  Question:  <)|`!
    op='|', a=<)(rev=)<)=93, b=`!(rev=!`)=65, a+b=158, rev='851' -> ^`(
"""

_BIJ = {'!': 6, '(': 1, ')': 9, '<': 3, '>': 0, '?': 4,
        '\\': 7, '^': 8, '`': 5, '}': 2}
_INV = {d: s for s, d in _BIJ.items()}


def _decode(s, m, rl):
    d0 = m[s[0]]
    d1 = m[s[1]]
    if rl:
        d0, d1 = d1, d0
    return d0 * 10 + d1


def _mul(a, b):
    return a * b


def _add(a, b):
    return a + b


# (transform_rl, transform_rr, transform_rres, op_fn)
_OP_CFG = {
    '+': ((True, True, True), _mul),
    '|': ((True, True, True), _add),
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
