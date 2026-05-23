def solve(question: str, examples: list) -> str:
    """TT decode: ']' = add, '+' = abs_diff; query ')' = mul."""
    _map = {"\\": 8, ">": 1, "`": 5, "(": 9, "{": 0, '"': 3, "$": 2, "@": 7, "%": 4, ":": 6}
    _inv = {v: k for k, v in _map.items()}
    _op_cfg = {
        "]": (False, False, False, "add"),
        "+": (False, False, False, "abs_diff"),
        ")": (False, False, False, "mul"),
    }
    _ops = {
        "add": lambda a, b: a + b,
        "abs_diff": lambda a, b: abs(a - b),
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

    def _enc(v, length):
        if v is None or v < 0:
            return None
        s = str(v).zfill(length)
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
    for rlen in sorted(ex_lens or all_lens or [len(str(raw)), 2, 3, 4]):
        out = _enc(raw, rlen)
        if out:
            return out
    return ""
