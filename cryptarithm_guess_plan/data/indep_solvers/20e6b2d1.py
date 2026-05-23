def solve(question: str, examples: list) -> str:
    """TT decode: '+' = concat (string-level LV||RV); '*' = mul; query '-' = sub."""
    _map = {"%": 0, "$": 8, "'": 1, "(": 3, "?": 9, "@": 7, "\\": 5, "]": 6, "`": 4, "{": 2}
    _inv = {v: k for k, v in _map.items()}
    _op_cfg = {
        "*": (False, False, False, "mul"),
        "-": (False, False, False, "sub"),
    }
    _ops = {
        "mul": lambda a, b: a * b,
        "sub": lambda a, b: a - b,
    }

    if len(question) != 5:
        return ""

    q_op = question[2]
    q_lv, q_rv = question[0:2], question[3:5]

    # '+' is string concatenation (no digit math)
    if q_op == "+":
        return q_lv + q_rv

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
    all_lens = sorted({len(str(e["output_value"])) for e in examples})
    natural = len(str(abs(raw))) if raw != 0 else 1
    # Prefer same-op example lengths; otherwise try the natural length first, then all example lengths.
    if ex_lens:
        candidates = ex_lens
    else:
        candidates = [natural] + [L for L in all_lens if L != natural]
        if not candidates:
            candidates = [natural, 2, 3, 4]
    for rlen in candidates:
        out = _enc(raw, rlen, rO, sign)
        if out:
            return out
    return ""
