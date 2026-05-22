def solve(question: str, examples: list) -> str:
    import os
    import sys

    _repo = "/home/kd/Desktop/proj/kaggle/nemotron"
    _crypto = os.path.join(_repo, "nemotron_data", "crypto_solver")
    for _p in (_repo, _crypto):
        if _p not in sys.path:
            sys.path.insert(0, _p)

    from solver_v6 import RULE_NAMES, RULE_FUNCS

    _map = {"}": 5, "&": 7, "]": 4, "#": 1, ">": 0, "[": 2, "%": 6, '"': 3, "|": 9, "/": 8}
    _op_names = {
        "*": "(LaddR)",
        "<": "(LsubR)[neg-prefix]",
        "`": "(LmulR)+1",
    }
    _rules = dict(zip(RULE_NAMES, RULE_FUNCS))

    if len(question) != 5:
        return ""
    op = question[2]
    if op not in _op_names:
        return ""
    try:
        d0, d1, d3, d4 = _map[question[0]], _map[question[1]], _map[question[3]], _map[question[4]]
    except KeyError:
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
