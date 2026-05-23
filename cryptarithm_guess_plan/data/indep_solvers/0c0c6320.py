def solve(question: str, examples: list) -> str:
    """TT decode: '-' = sub (sign-prefix on negative), '+' = add-1, query '*' = mul-1; no transforms."""
    _map = {"&": 9, ":": 4, ">": 3, "}": 0, "[": 6, "|": 7, "!": 1, '"': 2, "\\": 5, "{": 8}
    _inv = {v: k for k, v in _map.items()}
    _op_cfg = {
        "-": (False, False, False, "sub"),
        "+": (False, False, False, "add_m1"),
        "*": (False, False, False, "mul_m1"),
    }
    _ops = {
        "sub": lambda a, b: a - b,
        "add_m1": lambda a, b: a + b - 1,
        "mul_m1": lambda a, b: a * b - 1,
    }
    _sign = {"-": "-", "*": "*", "+": "+"}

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
    sign = _sign.get(q_op) if raw < 0 else None

    ex_lens = sorted(
        {
            len(str(e["output_value"]))
            for e in examples
            if len(str(e["input_value"])) == 5 and str(e["input_value"])[2] == q_op
        },
        reverse=True,
    )
    all_lens = sorted({len(str(e["output_value"])) for e in examples}, reverse=True)
    min_len = len(str(abs(raw))) + (1 if sign else 0)
    candidates = sorted(set((ex_lens or all_lens or []) + [min_len, 2, 3, 4]))
    for rlen in candidates:
        if rlen < min_len:
            continue
        out = _enc(raw, rlen, rO, sign)
        if out:
            return out
    return ""
