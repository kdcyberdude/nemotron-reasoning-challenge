def solve(question: str, examples: list) -> str:
    """TT decode: '+' = concat(rv,lv); '-' = rsub+1; '*' = mul+1. Sign-prefix on negative."""
    _map = {"<": 0, "$": 5, "}": 4, "&": 8, "@": 2, "[": 1, '"': 6, "'": 3, "|": 7, "(": 9}
    _inv = {v: k for k, v in _map.items()}
    _op_cfg = {
        "+": (False, False, False, "concat_rl"),
        "-": (True, False, True, "rsub+1"),
        "*": (True, True, False, "mul+1"),
    }
    _ops = {
        "add": lambda a, b: a + b,
        "sub": lambda a, b: a - b,
        "rsub": lambda a, b: b - a,
        "mul": lambda a, b: a * b,
        "concat_rl": lambda a, b: b * 100 + a,
        "concat_lr": lambda a, b: a * 100 + b,
        "mul+1": lambda a, b: a * b + 1,
        "mul-1": lambda a, b: a * b - 1,
        "rsub+1": lambda a, b: b - a + 1,
        "rsub-1": lambda a, b: b - a - 1,
        "sub+1": lambda a, b: a - b + 1,
        "sub-1": lambda a, b: a - b - 1,
        "add+1": lambda a, b: a + b + 1,
        "add-1": lambda a, b: a + b - 1,
    }

    if len(question) != 5:
        return ""

    q_op = question[2]
    if q_op not in _op_cfg:
        return ""
    q_lv, q_rv = question[0:2], question[3:5]

    rL, rR, rO, sem = _op_cfg[q_op]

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
    raw = _ops[sem](lv, rv)

    ex_lens = sorted(
        {
            len(str(e["output_value"]))
            for e in examples
            if len(str(e["input_value"])) == 5 and str(e["input_value"])[2] == q_op
        },
        reverse=True,
    )
    all_lens = sorted({len(str(e["output_value"])) for e in examples}, reverse=True)
    candidates = sorted(ex_lens or all_lens or [len(str(abs(raw))), 2, 3, 4])
    for rlen in candidates:
        out = _enc(raw, rlen, rO, q_op if raw < 0 else None)
        if out:
            return out
    return ""
