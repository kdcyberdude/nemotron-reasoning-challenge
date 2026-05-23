def solve(question: str, examples: list) -> str:
    """Cipher: 10-char bijection; ops: '}' = mul, '$' = abs_diff.

    All ops use NO reversals (rev_lv=False, rev_rv=False, rev_res=False).
    Output length matches: number of digits of raw (no zero padding beyond what's needed),
    but examples show body length varies — use observed lengths from examples of same op.
    """
    _map = {'!': 6, '#': 7, ')': 3, '<': 9, '?': 5, '`': 1, '{': 2, '"': 8, '&': 0, '/': 4}
    _inv = {v: k for k, v in _map.items()}
    # op_char -> (rev_lv, rev_rv, rev_res, op_name)
    _op_cfg = {
        "}": (False, False, False, "mul"),
        "$": (False, False, False, "abs_diff"),
    }
    _ops = {
        "mul": lambda a, b: a * b,
        "abs_diff": lambda a, b: abs(a - b),
    }

    if len(question) != 5:
        return ""
    q_op = question[2]
    if q_op not in _op_cfg:
        return ""
    q_lv, q_rv = question[0:2], question[3:5]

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

    def _enc(v, length, rev):
        if v is None or v < 0:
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
    lv = _dec(q_lv, rl)
    rv = _dec(q_rv, rr)
    if lv is None or rv is None:
        return ""
    raw = _ops[op_name](lv, rv)
    if raw is None:
        return ""

    # Output length is the natural digit count of raw (no zero padding).
    raw_digits = len(str(raw)) if raw != 0 else 1
    body = _enc(raw, raw_digits, rres)
    if body is None:
        return ""
    return body
