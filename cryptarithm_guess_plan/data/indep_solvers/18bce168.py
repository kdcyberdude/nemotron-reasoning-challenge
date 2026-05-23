def solve(question: str, examples: list) -> str:
    """TT decode: "'" = add, '?' = sub, ':' = mul. No reverses; sign-prefix on negative."""
    _map = {"$": 9, "&": 8, ")": 2, "<": 6, "@": 1, "^": 4, "`": 7, "{": 0, "}": 5}
    _inv = {v: k for k, v in _map.items()}
    _op_cfg = {
        "'": (False, False, False, "add"),
        "?": (False, False, False, "sub"),
        ":": (False, False, False, "mul"),
    }
    _ops = {
        "add": lambda a, b: a + b,
        "sub": lambda a, b: a - b,
        "mul": lambda a, b: a * b,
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
    candidates = sorted(ex_lens or all_lens or [len(str(abs(raw))), 2, 3, 4])
    # For mul op the output may be 4 chars; try larger lengths too
    if op_name == "mul":
        candidates = sorted(set(candidates + [4, 3, 2]))
    for rlen in candidates:
        out = _enc(raw, rlen, rO, q_op if raw < 0 else None)
        if out:
            return out
    # final fallback: try natural length of raw
    for rlen in [len(str(abs(raw))), 4, 3, 2]:
        out = _enc(raw, rlen, rO, q_op if raw < 0 else None)
        if out:
            return out
    return ""
