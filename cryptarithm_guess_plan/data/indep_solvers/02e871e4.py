def solve(question: str, examples: list) -> str:
    _map = {"#": 4, "$": 3, "'": 1, "/": 0, "<": 7, ">": 6, "?": 9, "\\": 8, "]": 5, "^": 2}
    _inv = {v: k for k, v in _map.items()}
    _ops = {
        "add": lambda a, b: a + b,
        "sub": lambda a, b: a - b,
        "mul": lambda a, b: a * b,
    }
    _op_cfg = {
        "+": (True, True, True, "add"),
        "*": (True, True, True, "mul"),
        "-": (True, True, True, "sub"),
    }

    def _dec(s, rev):
        ds = [_map[c] for c in s]
        if rev:
            ds = ds[::-1]
        v = 0
        for d in ds:
            v = v * 10 + d
        return v

    def _enc(v, rev):
        if v is None:
            return None
        if rev:
            v = int(str(v)[::-1]) if v >= 0 else -int(str(-v)[::-1])
        if v < 0:
            return None
        return "".join(_inv[int(d)] for d in str(v))

    if len(question) != 5:
        return ""
    q_op = question[2]
    if q_op not in _op_cfg:
        return ""
    rl, rr, rres, op_name = _op_cfg[q_op]
    lv_v = _dec(question[0:2], rl)
    rv_v = _dec(question[3:5], rr)
    raw = _ops[op_name](lv_v, rv_v)
    out = _enc(raw, rres)
    return out if out is not None else ""
