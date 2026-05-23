def solve(question: str, examples: list) -> str:
    """TT decode: '-' = sub, '+' = addm1; query '*' = mul. rev_left/right/output all True."""
    _map = {"!": 3, "$": 2, "'": 9, "(": 6, ")": 8, "/": 5, ":": 0, "@": 4, "\\": 1, "^": 7}
    _inv = {v: k for k, v in _map.items()}
    _op_cfg = {
        "-": (True, True, True, "sub"),
        "+": (True, True, True, "addm1"),
        "*": (True, True, True, "mul"),
    }
    _ops = {
        "add": lambda a, b: a + b,
        "sub": lambda a, b: a - b,
        "rsub": lambda a, b: b - a,
        "absdiff": lambda a, b: abs(a - b),
        "mul": lambda a, b: a * b,
        "add1": lambda a, b: a + b + 1,
        "addm1": lambda a, b: a + b - 1,
        "sub1": lambda a, b: a - b + 1,
        "subm1": lambda a, b: a - b - 1,
        "mul1": lambda a, b: a * b + 1,
        "mulm1": lambda a, b: a * b - 1,
    }

    if len(question) != 5:
        return ""

    q_op = question[2]
    if q_op not in _op_cfg:
        return ""
    q_lv, q_rv = question[0:2], question[3:5]
    rL, rR, rO, op_name = _op_cfg[q_op]

    def _dec(s, rev):
        try:
            ds = [_map[c] for c in s]
        except KeyError:
            return None
        if rev:
            ds = ds[::-1]
        return ds[0] * 10 + ds[1]

    def _enc(v, length, rev, sign=None):
        if v is None:
            return None
        if v < 0:
            if sign and length > 1:
                pos = _enc(abs(v), length - 1, rev, None)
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

    lv = _dec(q_lv, rL)
    rv = _dec(q_rv, rR)
    if lv is None or rv is None:
        return ""
    raw = _ops[op_name](lv, rv)

    ex_lens = sorted(
        {
            len(str(e["output_value"]))
            for e in examples
            if len(str(e["input_value"])) == 5 and str(e["input_value"])[2] == q_op
        },
        reverse=True,
    )
    all_lens = sorted({len(str(e["output_value"])) for e in examples}, reverse=True)
    candidates = sorted(set(ex_lens + all_lens + [len(str(abs(raw))), 2, 3, 4, 5]))
    for rlen in candidates:
        out = _enc(raw, rlen, rO, q_op if raw < 0 else None)
        if out:
            return out
    return ""
