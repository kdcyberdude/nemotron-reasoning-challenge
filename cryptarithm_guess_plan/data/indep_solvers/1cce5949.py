def solve(question: str, examples: list) -> str:
    """TT decode: '/' = mul, '-' = add (all rev); query '}' = rsub (rev_sub), sign-suffix on negative."""
    _map = {'"': 9, "$": 7, "%": 3, ">": 4, "?": 5, "[": 0, "\\": 6, "]": 1, "`": 2}
    _inv = {v: k for k, v in _map.items()}
    _op_cfg = {
        "/": (True, True, True, "mul"),
        "-": (True, True, True, "add"),
        "}": (True, True, True, "rsub"),
    }
    _ops = {
        "add": lambda a, b: a + b,
        "sub": lambda a, b: a - b,
        "rsub": lambda a, b: b - a,
        "mul": lambda a, b: a * b,
    }

    if len(question) != 5:
        return ""
    q_op = question[2]
    q_lv, q_rv = question[0:2], question[3:5]

    def _dec(s, rev=False):
        try:
            ds = [_map[c] for c in s]
        except KeyError:
            return None
        if rev:
            ds = ds[::-1]
        return ds[0] * 10 + ds[1]

    def _enc(v, length, rev=False, sign=None):
        if v is None:
            return None
        if v < 0:
            if not sign or length < 2:
                return None
            s = str(-v).zfill(length - 1)
            if len(s) != length - 1:
                return None
            if rev:
                s = s[::-1]
            try:
                body = "".join(_inv[int(d)] for d in s)
            except KeyError:
                return None
            # sign-suffix convention (sign appended at end)
            return body + sign
        s = str(v).zfill(length)
        if len(s) != length:
            return None
        if rev:
            s = s[::-1]
        try:
            return "".join(_inv[int(d)] for d in s)
        except KeyError:
            return None

    if q_op not in _op_cfg:
        return ""
    rL, rR, rO, sem = _op_cfg[q_op]
    lv, rv = _dec(q_lv, rL), _dec(q_rv, rR)
    if lv is None or rv is None:
        return ""
    raw = _ops[sem](lv, rv)
    sign = q_op if raw < 0 else None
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
