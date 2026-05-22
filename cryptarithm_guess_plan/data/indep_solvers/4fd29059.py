def solve(question: str, examples: list) -> str:
    import os
    import sys

    _repo = "/home/kd/Desktop/proj/kaggle/nemotron"
    _crypto = os.path.join(_repo, "nemotron_data", "crypto_solver")
    for _p in (_repo, _crypto):
        if _p not in sys.path:
            sys.path.insert(0, _p)

    from solver_v15 import RULES

    _map = {"[": 8, "'": 9, "%": 0, "{": 7, "-": 1, "}": 5, ":": 6, "!": 2, "(": 4, "]": 3}
    _op_names = {
        "+": "dp2_L0_L0pR0m",
        "-": "lin_LLs_K0_2_C10",
        "*": "dp4_R0_aL0R1_aL0R1_L1",
    }
    _rules = dict(RULES)

    if len(question) != 5:
        return ""
    op = question[2]
    if op not in _op_names:
        return ""
    try:
        d0, d1, d3, d4 = (
            _map[question[0]],
            _map[question[1]],
            _map[question[3]],
            _map[question[4]],
        )
    except KeyError:
        return ""
    rfn = _rules.get(_op_names[op])
    if rfn is None:
        return ""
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
