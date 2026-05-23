def solve(question: str, examples: list) -> str:
    """TT decode: '+' = add, '*' = mul (both rev-all); query '-' = sub rev-all w/ sign prefix."""
    _map = {"$": 5, "\\": 1, '"': 7, "^": 4, "{": 9, ":": 8, "!": 2, "?": 3, "'": 6, "|": 0}
    _inv = {v: k for k, v in _map.items()}
    _op_cfg = {
        "+": (True, True, True, "add"),
        "*": (True, True, True, "mul"),
        "-": (True, True, True, "sub"),
    }
    _ops = {
        "add": lambda a, b: a + b,
        "mul": lambda a, b: a * b,
        "sub": lambda a, b: a - b,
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
            return ds[1] * 10 + ds[0]
        return ds[0] * 10 + ds[1]

    def _enc(v, length, rev_out, sign=None):
        if v is None:
            return None
        if v < 0:
            if sign and length > 1:
                pos = _enc(abs(v), length - 1, rev_out, None)
                if pos is not None:
                    return sign + pos
            return None
        s = str(v)
        if len(s) > length:
            return None
        s = s.zfill(length)
        if rev_out:
            s = s[::-1]
        try:
            return "".join(_inv[int(d)] for d in s)
        except KeyError:
            return None

    rL, rR, rO, op_name = _op_cfg[q_op]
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
    _sign = {"-": "-"}
    sign = _sign.get(q_op)
    fallback = [len(str(abs(raw))) + (1 if raw < 0 and sign else 0), 1, 2, 3, 4]
    for rlen in sorted(ex_lens or all_lens or fallback):
        out = _enc(raw, rlen, rO, sign)
        if out:
            return out
    return ""
