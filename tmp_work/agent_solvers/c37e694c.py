"""Solver for cryptarithm_deduce problem c37e694c.

The bijection + per-op config was derived from the training examples by
cross-merging partial bijections (per operator) over the operation/transform
vocabulary.  Both operators (* and -) and all three training examples are
explained by:
  bijection: ' & ' = 0  '&' = 5  "'" = 0  '/' = 1  '>' = 8  '@' = 6
             '\\' = 4  ']' = 2  '{' = 9  '}' = 3  '%' = 7
  '*' : (rl=True,  rr=True,  rres=True,  op=mul)
        decode operands with digit order reversed; multiply;
        encode result with digit order reversed.
  '-' : (rl=False, rr=True,  rres=False, op=first_dig_diff)
        |first_digit(L) - first_digit(R)|  (L decoded normally, R reversed)

The solver applies the same rule to *any* 5-char input — including the
training examples (which it reproduces exactly) and the question.
"""

_BIJ = {'%': 7, '&': 5, "'": 0, '/': 1, '>': 8, '@': 6,
        '\\': 4, ']': 2, '{': 9, '}': 3}
_INV = {v: k for k, v in _BIJ.items()}

# Per-operator config: (rl, rr, rres, op_name)
_OP_CFG = {
    '*': (True, True, True, 'mul'),
    '-': (False, True, False, 'first_dig_diff'),
}


def _op_mul(a, b):
    return a * b


def _op_first_dig_diff(a, b):
    if a <= 0 or b <= 0:
        return None
    return abs(int(str(a)[0]) - int(str(b)[0]))


_OPS = {
    'mul': _op_mul,
    'first_dig_diff': _op_first_dig_diff,
}


def _dec(pair, rl):
    """Decode 2-char string -> integer via bijection."""
    try:
        d0, d1 = _BIJ[pair[0]], _BIJ[pair[1]]
    except KeyError:
        return None
    if rl:
        return d1 * 10 + d0
    return d0 * 10 + d1


def _enc(val, rlen, rres):
    """Encode integer -> symbol string via inverse bijection."""
    if val is None or val < 0:
        return None
    s = str(val)
    if len(s) > rlen:
        return None
    s = s.zfill(rlen)
    if rres:
        s = s[::-1]
    try:
        return ''.join(_INV[int(d)] for d in s)
    except KeyError:
        return None


def _apply(text, expected_len=None):
    if len(text) != 5:
        return ''
    ll = text[0:2]
    op = text[2]
    rr = text[3:5]
    cfg = _OP_CFG.get(op)
    if cfg is None:
        return ''
    rl, rr_t, rres, op_name = cfg
    lv = _dec(ll, rl)
    rv = _dec(rr, rr_t)
    if lv is None or rv is None:
        return ''
    raw = _OPS[op_name](lv, rv)
    if raw is None:
        return ''
    # Choose the result length.  For '*' (mul) the result is encoded with
    # length 4 (4-digit product or zero-padded); for '-' (first_dig_diff)
    # the result is a single digit (length 1).
    if expected_len is not None:
        out = _enc(raw, expected_len, rres)
        if out is not None:
            return out
    if op_name == 'mul':
        for rlen in (4, 3, 2, 1):
            out = _enc(raw, rlen, rres)
            if out is not None and len(out) == rlen:
                return out
    else:
        for rlen in (1, 2, 3, 4):
            out = _enc(raw, rlen, rres)
            if out is not None:
                return out
    return ''


def solve(question: str, examples: list) -> str:
    """Solve by applying the inferred bijection + op_cfg.

    Determines the output length from training examples that share the same
    operator, then applies the bijection + per-operator (transform, op).
    """
    q = str(question)
    if len(q) != 5:
        return ''
    op = q[2]
    same_op_lens = []
    for e in examples:
        iv = str(e['input_value'])
        ov = str(e['output_value'])
        if len(iv) == 5 and iv[2] == op:
            same_op_lens.append(len(ov))
    if same_op_lens:
        from collections import Counter
        ln = Counter(same_op_lens).most_common(1)[0][0]
        return _apply(q, ln)
    return _apply(q)
