def solve(question: str, examples: list) -> str:
    """TT decode: rL=rR=rO=True (all reversed); '-' = sub, '*' = mul; query '+' = add+1."""
    _map = {
        "!": 5, "$": 1, "%": 2, "<": 8, "?": 7,
        "]": 9, "{": 6, "|": 0, "}": 3, "[": 4,
    }
    _inv = {v: k for k, v in _map.items()}
    _op_cfg = {
        "-": (True, True, True, "sub"),
        "*": (True, True, True, "mul"),
        "+": (True, True, True, "add+1"),
    }
    _ops = {
        "add": lambda a, b: a + b,
        "sub": lambda a, b: a - b,
        "rev_sub": lambda a, b: b - a,
        "abs_diff": lambda a, b: abs(a - b),
        "mul": lambda a, b: a * b,
        "add+1": lambda a, b: a + b + 1,
        "add-1": lambda a, b: a + b - 1,
        "sub+1": lambda a, b: a - b + 1,
        "sub-1": lambda a, b: a - b - 1,
        "mul+1": lambda a, b: a * b + 1,
        "mul-1": lambda a, b: a * b - 1,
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
            if not sign:
                return None
            s = str(-v).zfill(length - 1)
            if len(s) != length - 1:
                return None
            if rev:
                s = s[::-1]
            try:
                return sign + "".join(_inv[int(d)] for d in s)
            except KeyError:
                return None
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

    # Determine output length: prefer lengths from examples with same op;
    # fall back to lengths from all examples; finally derive from raw magnitude.
    ex_lens = sorted(
        {
            len(str(e["output_value"]))
            for e in examples
            if len(str(e["input_value"])) == 5 and str(e["input_value"])[2] == q_op
        },
        reverse=True,
    )
    all_lens = sorted({len(str(e["output_value"])) for e in examples}, reverse=True)
    default_lens = [len(str(abs(raw))) + (1 if sign else 0), 2, 3, 4, 5]
    for rlen in sorted(ex_lens or all_lens or default_lens):
        out = _enc(raw, rlen, rO, sign)
        if out:
            return out
    return ""
