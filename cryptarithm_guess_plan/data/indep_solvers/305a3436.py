def solve(question: str, examples: list) -> str:
    """TT operands, rev_sub with op-prefix for '-', add-1 for query '+'."""
    _map = {"!": 5, "&": 1, "'": 9, "-": 0, "<": 2, "?": 6, "@": 8, "`": 3, "{": 7, "}": 4}
    _inv = {v: k for k, v in _map.items()}
    _ops = {
        "mul": lambda a, b: a * b,
        "rev_sub": lambda a, b: b - a,
        "add_m1": lambda a, b: a + b - 1,
    }
    _op_cfg = {
        "*": "mul",
        "-": "rev_sub",
        "+": "add_m1",
    }

    def _dec(s: str) -> int:
        d0, d1 = _map[s[0]], _map[s[1]]
        return d0 * 10 + d1

    def _enc(v: int, op: str) -> str | None:
        if v < 0:
            s = str(abs(v)).lstrip("0") or "0"
            return op + "".join(_inv[int(d)] for d in s)
        s = str(v).lstrip("0") or "0"
        return "".join(_inv[int(d)] for d in s)

    if len(question) != 5:
        return ""
    op = question[2]
    if op not in _op_cfg:
        return ""
    raw = _ops[_op_cfg[op]](_dec(question[0:2]), _dec(question[3:5]))
    out = _enc(raw, op)
    return out if out is not None else ""
