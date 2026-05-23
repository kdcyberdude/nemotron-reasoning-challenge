def solve(question: str, examples: list) -> str:
    """TT decode: '+' = add, '<' = sub with op-prefix; query '*' = mul."""
    _map = {"[": 1, "{": 6, "!": 3, "}": 7, "%": 9, "^": 0, ">": 5, "&": 4, "?": 8, "`": 2}
    _inv = {v: k for k, v in _map.items()}
    # (rev_L, rev_R, rev_O, op_name, fmt)  fmt in {"raw","op_prefix"}
    _op_cfg = {
        "+": (False, False, False, "add", "raw"),
        "<": (False, False, False, "sub", "op_prefix"),
        "*": (False, False, False, "mul", "raw"),
    }
    _ops = {
        "add": lambda a, b: a + b,
        "sub": lambda a, b: a - b,
        "mul": lambda a, b: a * b,
    }

    if len(question) != 5:
        return ""

    q_op = question[2]
    q_lv, q_rv = question[0:2], question[3:5]

    def _dec(s):
        try:
            ds = [_map[c] for c in s]
        except KeyError:
            return None
        return ds[0] * 10 + ds[1]

    def _enc(v, length, fmt, op_sym):
        if v is None:
            return None
        if fmt == "op_prefix":
            s = str(abs(v))
            if length is not None and length > 0:
                body_len = length - 1
                if len(s) > body_len:
                    return None
                s = s.zfill(body_len)
            try:
                return op_sym + "".join(_inv[int(d)] for d in s)
            except KeyError:
                return None
        if v < 0:
            return None
        s = str(v)
        if length is not None:
            if len(s) > length:
                return None
            s = s.zfill(length)
        try:
            return "".join(_inv[int(d)] for d in s)
        except KeyError:
            return None

    if q_op not in _op_cfg:
        return ""
    rL, rR, rO, op_name, fmt = _op_cfg[q_op]
    lv, rv = _dec(q_lv), _dec(q_rv)
    if lv is None or rv is None:
        return ""
    if rL:
        lv = (lv % 10) * 10 + lv // 10
    if rR:
        rv = (rv % 10) * 10 + rv // 10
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
    for rlen in sorted(ex_lens or all_lens or [len(str(abs(raw))), 2, 3, 4]):
        out = _enc(raw, rlen, fmt, q_op)
        if out:
            if rO:
                out = out[::-1]
            return out
    out = _enc(raw, None, fmt, q_op)
    if out and rO:
        out = out[::-1]
    return out or ""
