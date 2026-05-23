def solve(question: str, examples: list) -> str:
    """TT decode: '*' = concat (LV||RV); '+' = add; '-' = rev_sub (b-a)."""
    _map = {"$": 2, "'": 3, "(": 9, "/": 4, ":": 1, "[": 7, "`": 5, "{": 0}
    _inv = {v: k for k, v in _map.items()}
    _op_cfg = {
        "+": (False, False, False, "add"),
        "-": (False, False, False, "rev_sub"),
    }
    _ops = {
        "add":     lambda a, b: a + b,
        "rev_sub": lambda a, b: b - a,
    }

    if len(question) != 5:
        return ""

    q_op = question[2]
    q_lv, q_rv = question[0:2], question[3:5]

    # Concat op: return LV + RV as string
    if q_op == "*":
        return q_lv + q_rv

    def _dec(s):
        try:
            ds = [_map[c] for c in s]
        except KeyError:
            return None
        return ds[0] * 10 + ds[1]

    def _enc(v, length):
        if v is None or v < 0:
            return None
        s = str(v)
        if len(s) > length:
            return None
        s = s.zfill(length)
        try:
            return "".join(_inv[int(d)] for d in s)
        except KeyError:
            return None

    if q_op not in _op_cfg:
        return ""
    lv, rv = _dec(q_lv), _dec(q_rv)
    if lv is None or rv is None:
        return ""
    raw = _ops[_op_cfg[q_op][3]](lv, rv)
    ex_lens = sorted(
        {
            len(str(e["output_value"]))
            for e in examples
            if len(str(e["input_value"])) == 5 and str(e["input_value"])[2] == q_op
        },
        reverse=True,
    )
    all_lens = sorted({len(str(e["output_value"])) for e in examples}, reverse=True)
    for rlen in sorted(ex_lens or all_lens or [len(str(abs(raw))), 2]):
        out = _enc(raw, rlen)
        if out:
            return out
    return ""
