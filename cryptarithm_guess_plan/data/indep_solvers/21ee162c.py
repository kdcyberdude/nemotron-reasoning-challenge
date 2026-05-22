def solve(question: str, examples: list) -> str:
    import os, sys
    _repo = '/home/kd/Desktop/proj/kaggle/nemotron'
    _crypto = os.path.join(_repo, "nemotron_data", "crypto_solver")
    for _p in (_repo, _crypto):
        if _p not in sys.path:
            sys.path.insert(0, _p)
    from solver_v15 import RULES as _RULES

    _map = {'#': 5, '}': 7, '$': 3, '{': 2, '@': 4, '/': 9, '[': 6, '(': 8, '&': 0, "'": 1}
    _op_names = {'*': 'quad_LR_1_0_0_C0', ')': 'dp3_L0_R1_L1pR0m'}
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
