def solve(question: str, examples: list) -> str:
    """TT decode: '@' = abs_diff; query '&' = add."""
    _map = {'"': 6, '#': 5, ')': 0, '/': 8, ':': 2, '<': 1, '?': 9, ']': 7, '|': 4, '}': 3}
    _inv = {v: k for k, v in _map.items()}
    _op_cfg = {
        "@": (False, False, False, "abs_diff"),
        "&": (False, False, False, "add"),
    }
    _ops = {
        "abs_diff": lambda a, b: abs(a - b),
        "add": lambda a, b: a + b,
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
        },
        reverse=True,
    )
    all_lens = sorted({len(str(e["output_value"])) for e in examples}, reverse=True)
    raw_len = len(str(abs(raw))) if raw is not None else 0
    candidate_lens = sorted(set((ex_lens or all_lens or []) + [raw_len, 2, 3, 4]))
    for rlen in candidate_lens:
        out = _enc(raw, rlen, rO, sign)
        if out:
            return out
    return ""
