def solve(question: str, examples: list) -> str:
    """TT decode + standard ops; query '+' is add-1 (off-by-one)."""
    _map = {"!": 4, "&": 7, "%": 5, "}": 2, ">": 8, "/": 1, "$": 3, "]": 6, ")": 9}
    _inv = {v: k for k, v in _map.items()}
    _op_cfg = {
        "*": (False, False, False, "mul"),
        "-": (False, False, False, "sub"),
        "+": (False, False, False, "add_m1"),
    }
    _ops = {
        "mul": lambda a, b: a * b,
        "sub": lambda a, b: a - b,
        "add_m1": lambda a, b: a + b - 1,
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
    for rlen in ex_lens or [2, 3]:
        out = _enc(raw, rlen)
        if out:
            return out
    return ""
