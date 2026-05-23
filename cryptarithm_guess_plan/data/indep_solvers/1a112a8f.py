def solve(question: str, examples: list) -> str:
    """TT decode: '<' = add+1, '!' = mul; query '{' = sub."""
    _map = {
        '"': 1, ']': 5, '&': 9, '$': 2, '?': 8,
        '|': 3, '\\': 6, '>': 4, '[': 7, ')': 0,
    }
    _inv = {v: k for k, v in _map.items()}
    _op_cfg = {
        "<": (False, False, False, "add1"),
        "!": (False, False, False, "mul"),
        "{": (False, False, False, "sub"),
    }
    _ops = {
        "add": lambda a, b: a + b,
        "sub": lambda a, b: a - b,
        "mul": lambda a, b: a * b,
        "add1": lambda a, b: a + b + 1,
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
    ex_lens = sorted(
        {
            len(str(e["output_value"]))
            for e in examples
            if len(str(e["input_value"])) == 5 and str(e["input_value"])[2] == q_op
        }
    )
    candidate_lens = ex_lens if ex_lens else [len(str(abs(raw))), 2, 3, 4]
    for rlen in sorted(set(candidate_lens)):
        out = _enc(raw, rlen, rO, sign)
        if out:
            return out
    return ""
