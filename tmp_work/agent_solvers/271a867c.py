def solve(question: str, examples: list) -> str:
    """Cryptarithm with single shared bijection across ops.
    Derived from examples:
      '$<+&}' -> '{<'   (13 + 70 = 83 -> 83)
      '>|-":' -> '$&'   (62 - 45 = 17 -> 17, after reversing lv and rv)
      '{{+{}' -> '$|{'  (88 + 80 = 168)
      '<&*{{' -> '|"{"' (73 * 88 + 73 + 88 = 6585, after reversing lv only)
    """
    _map = {'"': 5, '$': 1, '&': 7, ':': 4, '<': 3, '>': 2,
            '?': 9, '{': 8, '|': 6, '}': 0}
    _inv = {v: k for k, v in _map.items()}
    _op_cfg = {
        '+': ((False, False, False), 'add'),
        '-': ((True,  True,  False), 'sub'),
        '*': ((True,  False, False), 'mul_plus_sum'),
    }
    _concat = {}
    _sign = {}

    if len(question) != 5:
        return ""
    q_op = question[2]
    q_lv, q_rv = question[0:2], question[3:5]
    if q_op in _concat:
        return (q_lv + q_rv) if _concat[q_op] == "fwd" else (q_rv + q_lv)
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

    _ops = {
        "add":          lambda a, b: a + b,
        "sub":          lambda a, b: a - b,
        "mul":          lambda a, b: a * b,
        "mul_plus_sum": lambda a, b: a * b + a + b,
    }

    (rl, rr, rres), op_name = _op_cfg[q_op]
    lv_v = _dec(q_lv, rl)
    rv_v = _dec(q_rv, rr)
    if lv_v is None or rv_v is None:
        return ""
    raw = _ops[op_name](lv_v, rv_v)
    if raw is None:
        return ""

    if raw < 0 and _sign.get(q_op):
        _min_len = len(str(abs(raw))) + 1
    elif raw < 0:
        return ""
    else:
        _min_len = max(1, len(str(raw)))
    # Use the natural length of raw (no zero-padding) — examples in this problem
    # encode raw at its natural length (e.g. 17 -> '$&', 168 -> '$|{', 4 -> ':').
    candidates = [_min_len, _min_len + 1]
    seen = set()
    for _rlen in candidates:
        if _rlen in seen:
            continue
        seen.add(_rlen)
        _out = _enc(raw, _rlen, rres, _sign.get(q_op))
        if _out:
            return _out
    return ""
