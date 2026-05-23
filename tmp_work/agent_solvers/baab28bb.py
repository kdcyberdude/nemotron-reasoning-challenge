def solve(question: str, examples: list) -> str:
    """Cryptarithm with per-operator transforms and shared bijection.
      '+': bitwise_or with no_rev_lv, rev_rv=True, rev_res=True
      '-': bitwise_and with rev_lv=True, no_rev_rv, no_rev_res
      '*': cross_mul with no_rev (result is 4 digits)
    """
    _bij = {':': 8, '{': 6, '#': 9, '\\': 0, '>': 1, '"': 2, '|': 4, '!': 7, '/': 3, '$': 5}
    _inv = {v: k for k, v in _bij.items()}
    # (rev_lv, rev_rv, rev_res, op_name)
    _cfg = {
        '+': (False, True,  True,  'bitwise_or'),
        '-': (True,  False, False, 'bitwise_and'),
        '*': (False, False, False, 'cross_mul'),
    }
    _ops = {
        'bitwise_or':  lambda a, b: a | b,
        'bitwise_and': lambda a, b: a & b,
        'cross_mul':   lambda a, b: (a // 10) * (b // 10) + (a % 10) * (b % 10),
    }
    if len(question) != 5:
        return ""
    q_lv = question[0:2]
    q_op = question[2]
    q_rv = question[3:5]
    if q_op not in _cfg:
        return ""
    rl, rr, rres, op_name = _cfg[q_op]
    try:
        ds_lv = [_bij[c] for c in q_lv]
        ds_rv = [_bij[c] for c in q_rv]
    except KeyError:
        return ""
    if rl:
        ds_lv = ds_lv[::-1]
    if rr:
        ds_rv = ds_rv[::-1]
    lvv = ds_lv[0] * 10 + ds_lv[1]
    rvv = ds_rv[0] * 10 + ds_rv[1]
    raw = _ops[op_name](lvv, rvv)
    if raw is None or raw < 0:
        return ""
    # Determine result length from examples with same op
    ex_lens = sorted(
        {len(str(e["output_value"])) for e in examples
         if len(str(e["input_value"])) == 5 and str(e["input_value"])[2] == q_op},
        reverse=True,
    )
    all_lens = sorted({len(str(e["output_value"])) for e in examples}, reverse=True)
    for rlen in (ex_lens or all_lens or [2, 3, 4]):
        s = str(raw)
        if len(s) > rlen:
            continue
        s = s.zfill(rlen)
        if rres:
            s = s[::-1]
        try:
            return "".join(_inv[int(d)] for d in s)
        except KeyError:
            continue
    return ""
