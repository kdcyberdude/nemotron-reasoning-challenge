def solve(question: str, examples: list) -> str:
    """TT decode: '*' = add, '<' = sub; unseen '-' = symbol concat (lv+rv)."""
    _map = {"@": 1, "$": 2, "#": 4, "^": 3, "'": 6, "}": 8, "?": 0, "(": 5, "{": 9, "&": 7}
    _inv = {v: k for k, v in _map.items()}
    _op_cfg = {
        "*": (False, False, False, "add"),
        "<": (False, False, False, "sub"),
    }
    _ops = {
        "add": lambda a, b: a + b,
        "sub": lambda a, b: a - b,
    }

    if len(question) != 5:
        return ""

    q_op = question[2]
    q_lv, q_rv = question[0:2], question[3:5]

    if q_op == "-":
        return q_lv + q_rv

    def _dec(s):
        try:
            ds = [_map[c] for c in s]
        except KeyError:
            return None
        return ds[0] * 10 + ds[1]

    def _enc(v, length, sign=None):
        if v is None:
            return None
        if v < 0:
            if sign and length > 1:
                pos = _enc(abs(v), length - 1, None)
                if pos is not None:
                    return sign + pos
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
    _sign = {"<": "<"}
    for rlen in sorted(ex_lens or all_lens or [len(str(abs(raw))), 1, 2, 3, 4]):
        out = _enc(raw, rlen, _sign.get(q_op))
        if out:
            return out
    return ""
