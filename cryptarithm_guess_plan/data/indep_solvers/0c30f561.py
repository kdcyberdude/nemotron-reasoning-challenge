def solve(question: str, examples: list) -> str:
    """TT decode: '*' = mul-1 (lv*rv - 1); query '-' = sub with sign-prefix on negative."""
    _map = {'\\': 1, '#': 7, '<': 2, '%': 6, ']': 4, '>': 9, '^': 8, '`': 3}
    _inv = {v: k for k, v in _map.items()}
    _op_cfg = {
        "*": (False, False, False, "mul_m1"),
        "-": (False, False, False, "sub"),
    }
    _ops = {
        "mul_m1": lambda a, b: a * b - 1,
        "sub": lambda a, b: a - b,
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
            if not sign or length < 1:
                return None
            s = str(-v)
            if len(s) > length - 1 and length > 1:
                return None
            # for length==1 (sign + body), body has 1 char
            body_len = length - 1 if length > 1 else len(s)
            if len(s) > body_len:
                return None
            s = s.zfill(body_len) if body_len > 0 else s
            if rev:
                s = s[::-1]
            try:
                return sign + "".join(_inv[int(d)] for d in s)
            except KeyError:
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

    lv, rv = _dec(q_lv, rL), _dec(q_rv, rR)
    if lv is None or rv is None:
        return ""
    raw = _ops[sem](lv, rv)
    sign = q_op if raw < 0 else None

    if raw < 0:
        # Negative result: encode sign-prefix + body of abs value
        # Try body lengths from minimal (no leading zeros) to several
        abs_len = len(str(-raw))
        for body_len in range(abs_len, abs_len + 3):
            out = _enc(raw, body_len + 1, rO, sign)
            if out:
                return out
        return ""

    # Non-negative path: try lengths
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
        out = _enc(raw, rlen, rO, sign)
        if out:
            return out
    return ""
