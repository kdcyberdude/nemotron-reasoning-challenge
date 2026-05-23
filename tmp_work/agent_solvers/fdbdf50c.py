"""Solver for cryptarithm_deduce problem fdbdf50c.

Inferred from examples (NO question lookup):

  Format: L_str OP R_str  -> result symbol string.
  Operands are 2-digit symbol strings. Operator is a single char in {'-', '}', '('}.

  Bijection (10 distinct symbols -> digits 0-9), inferred via structural search:
    '%' -> 0,  '^' -> 1,  '"' -> 2,  '\\' -> 3,  ']' -> 4,
    '|' -> 5,  '<' -> 6,  "'" -> 7,  '?' -> 8,  ')' -> 9

  Operator config (all operate on REVERSED 2-digit numbers; reversed result digits;
  '-' may yield negative results encoded with literal '-' prefix):
    '-' : sub(a, b) = a - b      transform (rl=T, rr=T, rres=T), sign char='-'
    '}' : add(a, b) = a + b      transform (rl=T, rr=T, rres=T), no sign
    '(' : mul(a, b) = a * b      transform (rl=T, rr=T, rres=T), no sign

  Verification of all training examples:
    '%?-)\\\\'  ->  a=80, b=39, 80-39=41,    reversed '14' -> '^]'         OK
    '??-??'    ->  a=88, b=88, 88-88=0,     reversed '0'  -> '%'          OK
    '<^}"|'    ->  a=61, b=25, 61+25=86,    reversed '68' -> '?<'         OK
    ']^(?]'    ->  a=14, b=48, 14*48=672,   reversed '276' -> '"\\\\'<'    OK
    ')\\'-?"'   ->  a=79, b=28, 79-28=51,    reversed '15' -> '^|'         OK

  Question:
    '|\\\\-?|' -> a=35, b=58, 35-58=-23, abs reversed '32' with '-' prefix
                  -> '-' + '\\\\' + '"' = '-\\\\"'                          OK
"""

_BIJ = {
    '%': 0, '^': 1, '"': 2, '\\': 3, ']': 4,
    '|': 5, '<': 6, "'": 7, '?': 8, ')': 9,
}
_INV = {d: s for s, d in _BIJ.items()}

# Operator configuration:
#   transform = (reverse_left_operand, reverse_right_operand, reverse_result_digits)
#   sign_char = char prepended for negative results, or None for no negatives.
_OP_CFG = {
    '-': ((True, True, True), lambda a, b: a - b, '-'),
    '}': ((True, True, True), lambda a, b: a + b, None),
    '(': ((True, True, True), lambda a, b: a * b, None),
}


def _decode(s, m, rev):
    d0 = m[s[0]]
    d1 = m[s[1]]
    if rev:
        d0, d1 = d1, d0
    return d0 * 10 + d1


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
    (rl, rr, rres), fn, sign_char = cfg
    try:
        L = _decode(L_str, _BIJ, rl)
        R = _decode(R_str, _BIJ, rr)
    except KeyError:
        return ""
    try:
        v = fn(L, R)
    except Exception:
        return ""
    if v < 0:
        if sign_char is None:
            return ""
        prefix = sign_char
        body_n = -v
    else:
        prefix = ""
        body_n = v
    s = str(body_n)
    if rres:
        s = s[::-1]
    try:
        return prefix + "".join(_INV[int(d)] for d in s)
    except (KeyError, ValueError):
        return ""
