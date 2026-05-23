def solve(question: str, examples: list) -> str:
    """TT decode for puzzle 2e9973b7: '+' = concat (LV+RV); other ops = arithmetic.

    Bijection cracked from the 4 arithmetic examples:
        '"'=7  '%'=0  ')'=5  '?'=2  '['=4
        '\\'=1 ']'=8  '`'=6  '|'=3  '}'=9

    Op configurations (sem, rL, rR, rO):
        '-' : ('absdiff', False, False, False)   # |a-b|
        '*' : ('mul',     False, False, False)   # a*b
        '+' : concat (q_lv + q_rv)
    """
    _map = {
        '"': 7, '%': 0, ')': 5, '?': 2, '[': 4,
        '\\': 1, ']': 8, '`': 6, '|': 3, '}': 9,
    }
    _inv = {v: k for k, v in _map.items()}
    _op_cfg = {
        '-': (False, False, False, 'absdiff'),
        '*': (False, False, False, 'mul'),
    }
    _ops = {
        'add':     lambda a, b: a + b,
        'sub':     lambda a, b: a - b,
        'rsub':    lambda a, b: b - a,
        'absdiff': lambda a, b: abs(a - b),
        'mul':     lambda a, b: a * b,
    }

    if len(question) != 5:
        return ""
    q_op = question[2]
    q_lv, q_rv = question[0:2], question[3:5]

    # '+' acts as a concat operator for this puzzle
    if q_op == "+":
        return q_lv + q_rv

    def _dec(s, rev=False):
        try:
            ds = [_map[c] for c in s]
        except KeyError:
            return None
        if rev:
            ds = ds[::-1]
        v = 0
        for x in ds:
            v = v * 10 + x
        return v

    def _enc(v, length, rev=False, sign=None):
        if v is None:
            return None
        if v < 0:
            if not sign:
                return None
            s = str(-v).zfill(length - 1)
            if len(s) != length - 1:
                return None
            if rev:
                s = s[::-1]
            try:
                return sign + "".join(_inv[int(d)] for d in s)
            except KeyError:
                return None
        s = str(v).zfill(length)
        if len(s) != length:
            return None
        if rev:
            s = s[::-1]
        try:
            return "".join(_inv[int(d)] for d in s)
        except KeyError:
            return None

    if q_op not in _op_cfg:
        return ""
    rL, rR, rO, sem = _op_cfg[q_op]
    lv, rv = _dec(q_lv, rL), _dec(q_rv, rR)
    if lv is None or rv is None:
        return ""
    raw = _ops[sem](lv, rv)
    sign = q_op if raw < 0 else None

    # Try output lengths: prefer lengths seen for this op, then any seen length,
    # then a small set of natural fallback lengths.
    ex_lens = sorted({
        len(str(e["output_value"]))
        for e in examples
        if len(str(e["input_value"])) == 5 and str(e["input_value"])[2] == q_op
    })
    all_lens = sorted({len(str(e["output_value"])) for e in examples})
    fallback = [len(str(abs(raw))), 2, 3, 4, 5]
    seen = []
    for L in list(ex_lens) + list(all_lens) + fallback:
        if L not in seen and L > 0:
            seen.append(L)

    for rlen in seen:
        out = _enc(raw, rlen, rO, sign)
        if out:
            return out
    return ""
