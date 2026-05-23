def solve(question: str, examples: list) -> str:
    """TT decode: '#' = mul (rL,rR,rO=True); query '+' = sub (rL,rR,rO=True)."""
    _map = {")": 0, '"': 1, "&": 2, "]": 3, "(": 4, "{": 5, "^": 6, "?": 7, "!": 8, "$": 9}
    _inv = {v: k for k, v in _map.items()}
    _ops = {
        "add": lambda a, b: a + b,
        "sub": lambda a, b: a - b,
        "mul": lambda a, b: a * b,
    }
    _op_cfg = {
        "#": (True, True, True, "mul"),
        "+": (True, True, True, "sub"),
    }

    def _dec(s, rev):
        ds = [_map[c] for c in s]
        if rev:
            ds = ds[::-1]
        v = 0
        for d in ds:
            v = v * 10 + d
        return v

    def _enc(v, rev):
        if v is None:
            return None
        if rev:
            v = int(str(v)[::-1]) if v >= 0 else -int(str(-v)[::-1])
        if v < 0:
            return None
        try:
            return "".join(_inv[int(d)] for d in str(v))
        except KeyError:
            return None

    if len(question) != 5:
        return ""
    q_op = question[2]
    if q_op not in _op_cfg:
        return ""
    try:
        rl, rr, rres, op_name = _op_cfg[q_op]
        lv = _dec(question[0:2], rl)
        rv = _dec(question[3:5], rr)
    except KeyError:
        return ""
    raw = _ops[op_name](lv, rv)
    out = _enc(raw, rres)
    return out if out is not None else ""
