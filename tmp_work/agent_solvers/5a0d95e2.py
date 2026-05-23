"""Solver for cryptarithm_deduce problem 5a0d95e2.

Inferred from examples (NO question lookup):
  Format: L0 L1 OP R0 R1  ->  result symbol string (with optional sign prefix)

  Bijection (10 distinct symbols -> digits 0-9):
    @ -> 0, ) -> 1, ( -> 2, / -> 3, | -> 4, & -> 5, " -> 6, { -> 7, [ -> 8, # -> 9

  Operator config:
    '-' : sub          a - b          ('-' prefix for negative)
    '+' : concat       a||b           (just drops the operator: L_str + R_str)
    '*' : mul_plus_1   a * b + 1      (4-char zero-padded result)

  Verification on training:
    {{-((   : L=77, R=22, 77 - 22 = 55      -> &&    OK
    ((-##   : L=22, R=99, 22 - 99 = -77     -> -{{   OK ('-' sign + |77|='{{')
    [@+|&   : concat ->  '[@' + '|&' = [@|& OK
    |)*[{   : L=41, R=87, 41*87+1 = 3568    -> /&"[  OK (digits 3,5,6,8)
    [#+#"   : concat -> '[#' + '#"' = [##"  OK
  Question:
    {@*|{   : L=70, R=47, 70*47+1 = 3291    -> /(#)  (digits 3,2,9,1)
"""

# Hardcoded bijection and op_cfg discovered via structural search over examples.
_BIJ = {'@': 0, ')': 1, '(': 2, '/': 3, '|': 4, '&': 5, '"': 6, '{': 7, '[': 8, '#': 9}
_INV = {v: k for k, v in _BIJ.items()}


def _decode_pair(s, m):
    return m[s[0]] * 10 + m[s[1]]


def _encode_int(v, length, inv):
    """Encode non-negative int v as `length` chars (zero-padded). Returns None on failure."""
    if v is None or v < 0:
        return None
    ps = str(v)
    if len(ps) > length:
        return None
    ps = ps.zfill(length)
    try:
        return "".join(inv[int(d)] for d in ps)
    except (KeyError, ValueError):
        return None


def solve(question, examples):
    q = str(question)
    if len(q) != 5:
        return ""
    L_str = q[:2]
    op = q[2]
    R_str = q[3:5]

    # '+' is a pure concat (drops operator): output = L_str + R_str
    if op == '+':
        return L_str + R_str

    # '-' : standard subtraction; negative result uses '-' as sign prefix, magnitude in 2 chars.
    if op == '-':
        try:
            L = _decode_pair(L_str, _BIJ)
            R = _decode_pair(R_str, _BIJ)
        except KeyError:
            return ""
        v = L - R
        if v >= 0:
            return _encode_int(v, 2, _INV) or ""
        body = _encode_int(-v, 2, _INV)
        if body is None:
            return ""
        return "-" + body

    # '*' : a*b + 1, encoded as 4 chars (zero-padded)
    if op == '*':
        try:
            L = _decode_pair(L_str, _BIJ)
            R = _decode_pair(R_str, _BIJ)
        except KeyError:
            return ""
        v = L * R + 1
        return _encode_int(v, 4, _INV) or ""

    return ""
