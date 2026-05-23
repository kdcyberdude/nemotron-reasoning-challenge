def solve(question: str, examples: list) -> str:
    """Custom ops: + = a+b, - = b-a (sign '-'), * = a*b - 1.
    Bijection learned by global search; verified on all 5 examples.
    """
    _map = {'!': 0, '"': 8, '#': 3, '(': 7, ')': 5, '<': 1, ']': 4, '^': 6, '`': 2, '}': 9}
    _inv = {v: k for k, v in _map.items()}
    _sign = {'-': '-'}
    _op_cfg = {
        '+': (False, False, False, 'add'),
        '*': (False, False, False, 'mul_m1'),
        '-': (False, False, False, 'b_minus_a'),
    }
    _ops = {
        'add': lambda a, b: a + b,
        'mul_m1': lambda a, b: a * b - 1,
        'b_minus_a': lambda a, b: b - a,
    }

    if len(question) != 5:
        return ""
    q_op = question[2]
    q_lv, q_rv = question[0:2], question[3:5]
    if q_op not in _op_cfg:
        return ""

    def _dec(s, rev):
        try:
            ds = [_map[c] for c in s]
        except KeyError:
            return None
        if rev:
            ds = ds[::-1]
        v = 0
        for d in ds:
            v = v * 10 + d
        return v

    def _enc(v, length, rev, sign=None):
        if v is None:
            return None
        if v < 0:
            if sign and length > 1:
                pos = _enc(abs(v), length - 1, rev)
                if pos is not None:
                    return sign + pos
            return None
        s = str(v)
        if len(s) > length:
            return None
        s = s.zfill(length)
        if rev:
            s = s[::-1]
        try:
            return "".join(_inv[int(d)] for d in s)
        except KeyError:
            return None

    rl, rr, rres, op_name = _op_cfg[q_op]
    lv_v = _dec(q_lv, rl)
    rv_v = _dec(q_rv, rr)
    if lv_v is None or rv_v is None:
        return ""
    raw = _ops[op_name](lv_v, rv_v)
    if raw is None:
        return ""

    # Determine candidate output lengths from examples matching the question's operator
    sign_c = _sign.get(q_op)
    ex_lens = []
    for e in examples:
        iv = str(e['input_value'])
        ov = str(e['output_value'])
        if len(iv) == 5 and iv[2] == q_op:
            body = ov[1:] if sign_c and ov.startswith(sign_c) else ov
            ex_lens.append(len(body))
    all_lens = sorted({len(str(e['output_value'])) for e in examples}, reverse=True)
    cand_lens = sorted(set(ex_lens), reverse=True) or all_lens or [2, 3, 4]

    # For sign-prefixed answers (e.g. '-'), the body length is what matters.
    # For positive results, the natural digit length is preferred.
    nat = len(str(abs(raw)))
    if raw < 0 and sign_c:
        # Need length = nat + 1 (sign prefix) at minimum; examples already give body length
        try_lens = [nat + 1] + [L for L in cand_lens if L != nat + 1]
    else:
        try_lens = [nat] + [L for L in cand_lens if L != nat]
    for L in try_lens:
        out = _enc(raw, L, rres, sign_c)
        if out is not None:
            return out
    return ""
