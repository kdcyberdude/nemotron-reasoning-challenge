def solve(question: str, examples: list) -> str:
    import os, sys
    _repo = '/home/kd/Desktop/proj/kaggle/nemotron'
    _crypto = os.path.join(_repo, "nemotron_data", "crypto_solver")
    for _p in (_repo, _crypto):
        if _p not in sys.path:
            sys.path.insert(0, _p)
    from solver_v15 import RULES as _RULES

    _map = {'|': 0, '^': 2, '`': 3, '#': 1, '@': 4, ')': 6, ':': 9, '"': 7}
    _op_names = {
        '+': 'dp4_L1pR1c_L1_R0_R1',
        '*': 'dp4_L1pR0m_L0pR1m_R0_R1',
        '-': 'lin_LR_K2_-2_C5',
    }
    _rules = {n: fn for n, fn in _RULES}

    if len(question) != 5:
        return ""
    op = question[2]
    if op not in _op_names or _op_names[op] not in _rules:
        return ""

    # Resolve digit assignments for question symbols. Symbols in _map use the
    # cached bijection. Symbols outside _map (novel to the question) are
    # assigned any unused digit — the locked rule must be invariant to that
    # choice for the answer to be well-defined.
    used = set(_map.values())
    ext = dict(_map)
    for c in (question[0], question[1], question[3], question[4]):
        if c not in ext:
            for d in range(10):
                if d not in used:
                    ext[c] = d
                    used.add(d)
                    break
            else:
                return ""

    try:
        d0 = ext[question[0]]
        d1 = ext[question[1]]
        d3 = ext[question[3]]
        d4 = ext[question[4]]
    except KeyError:
        return ""

    rfn = _rules[_op_names[op]]
    try:
        r = rfn(d0, d1, d3, d4, op)
    except Exception:
        return ""
    if r is None:
        return ""

    inv = {v: k for k, v in ext.items()}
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
