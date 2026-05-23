def solve(question: str, examples: list) -> str:
    """TT decode: '*' = max%min, '<' = mul; query '\\' = add."""
    _map = {')': 7, ':': 2, '{': 6, '$': 9, ']': 4, '/': 5,
            '@': 3, '|': 1, "'": 0, '&': 8}
    _inv = {v: k for k, v in _map.items()}
    _op_cfg = {
        "*": (False, False, False, "maxmodmin"),
        "<": (False, False, False, "mul"),
        "\\": (False, False, False, "add"),
    }
    _ops = {
        "add": lambda a, b: a + b,
        "sub": lambda a, b: a - b,
        "mul": lambda a, b: a * b,
        "maxmodmin": lambda a, b: max(a, b) % min(a, b) if min(a, b) != 0 else 0,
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

    if q_op not in _op_cfg:
        return ""
    rL, rR, rO, sem = _op_cfg[q_op]
    lv, rv = _dec(q_lv, rL), _dec(q_rv, rR)
    if lv is None or rv is None:
        return ""
    raw = _ops[sem](lv, rv)
    sign = q_op if raw < 0 else None

    # Prefer output lengths from same-op examples; otherwise use natural length
    # (avoids zero-padding when no same-op evidence exists).
    ex_lens = sorted(
        {
            len(str(e["output_value"]))
            for e in examples
            if len(str(e["input_value"])) == 5 and str(e["input_value"])[2] == q_op
        }
    )
    if ex_lens:
        for rlen in ex_lens:
            out = _enc(raw, rlen, rO, sign)
            if out:
                return out
    # No same-op evidence — render at natural length
    nat = len(str(abs(raw))) if raw != 0 else 1
    out = _enc(raw, nat, rO, sign)
    if out:
        return out
    # Last resort: try all-example lengths
    for rlen in sorted({len(str(e["output_value"])) for e in examples}):
        out = _enc(raw, rlen, rO, sign)
        if out:
            return out
    return ""
