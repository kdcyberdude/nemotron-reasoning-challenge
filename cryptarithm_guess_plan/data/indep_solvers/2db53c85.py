def solve(question: str, examples: list) -> str:
    """TT decode: '+' = add+1; '-' = sub with sign-prefix; query '*' = mul-1."""
    _map = {">": 9, "&": 6, ")": 4, "<": 1, "]": 8, ":": 3, "|": 5, "{": 7, "'": 2, "/": 0}
    _inv = {v: k for k, v in _map.items()}
    _op_cfg = {
        "+": (False, False, False, "add1"),
        "-": (False, False, False, "sub"),
        "*": (False, False, False, "mul-1"),
    }
    _ops = {
        "add1": lambda a, b: a + b + 1,
        "sub": lambda a, b: a - b,
        "mul-1": lambda a, b: a * b - 1,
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

    ex_lens = {
        len(str(e["output_value"]))
        for e in examples
        if len(str(e["input_value"])) == 5 and str(e["input_value"])[2] == q_op
    }
    all_lens = {len(str(e["output_value"])) for e in examples}
    # Prefer same-op lengths; if none (e.g. '*' not in examples), use natural length of raw
    # plus all observed lengths so we cover both shorter and longer outputs.
    if ex_lens:
        candidates = sorted(ex_lens)
    else:
        nat = len(str(abs(raw))) if raw != 0 else 1
        if raw < 0:
            nat += 1  # account for sign-prefix
        candidates = sorted({nat} | all_lens | {2, 3, 4})
    for rlen in candidates:
        out = _enc(raw, rlen, rO, q_op if raw < 0 else None)
        if out:
            return out
    return ""
