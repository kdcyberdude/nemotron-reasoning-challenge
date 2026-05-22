def solve(question: str, examples: list) -> str:
    import os
    import sys

    _repo = "/home/kd/Desktop/proj/kaggle/nemotron"
    _crypto = os.path.join(_repo, "nemotron_data", "crypto_solver")
    for _p in (_repo, _crypto):
        if _p not in sys.path:
            sys.path.insert(0, _p)
    from solver_v11 import RULES as _RULES

    _map = {"|": 4, "&": 0, "#": 2, "(": 3, "{": 6, "]": 1, "}": 8, ">": 9, "`": 7, "!": 5, "?": 2}
    _op_names = {"@": "add", ")": "mul", "?": "lin_K1-1_K21_C0_signed"}
    _rules = {n: fn for n, fn in _RULES}

    if len(question) != 5:
        return ""
    try:
        d0, d1, d3, d4 = _map[question[0]], _map[question[1]], _map[question[3]], _map[question[4]]
    except KeyError:
        return ""
    op = question[2]
    if op not in _op_names or _op_names[op] not in _rules:
        return ""
    rfn = _rules[_op_names[op]]
    try:
        r = rfn(d0, d1, d3, d4, op)
    except Exception:
        return ""
    if r is None:
        return ""
    inv = {v: k for k, v in _map.items()}
    parts = []
    for x in r:
        if isinstance(x, str):
            parts.append(x)
        else:
            s = inv.get(x)
            if s is None:
                return ""
            parts.append(s)
    return "".join(parts)
