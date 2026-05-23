def solve(question: str, examples: list) -> str:
    _map = {'!': 3, '#': 0, '%': 5, '&': 7, '<': 1, '?': 6, '[': 9, '^': 2, '`': 8, '|': 4}
    _inv = {v: k for k, v in _map.items()}
    _op_cfg = {'+': (True, True, True, 'add'), '-': (True, True, True, 'sub')}
    _concat = {}
    _sign = {'-': '-'}
    if len(question) != 5: return ""
    q_op = question[2]
    q_lv, q_rv = question[0:2], question[3:5]
    if q_op in _concat:
        return (q_lv+q_rv) if _concat[q_op] == "fwd" else (q_rv+q_lv)
    if q_op not in _op_cfg: return ""
    def _dec(s, rev):
        try: ds = [_map[c] for c in s]
        except KeyError: return None
        if rev: ds = ds[::-1]
        v = 0
        for d in ds: v = v*10+d
        return v
    def _enc(v, inv, length, rev, sign=None):
        if v is None: return None
        if v < 0:
            if sign and length > 1:
                pos = _enc(abs(v), inv, length-1, rev)
                if pos is not None: return sign+pos
            return None
        s = str(v)
        if len(s) > length: return None
        s = s.zfill(length)
        if rev: s = s[::-1]
        try: return "".join(inv[int(d)] for d in s)
        except KeyError: return None
    _ops = {"add": lambda a,b:a+b, "sub": lambda a,b:a-b, "abs_diff": lambda a,b:abs(a-b),
              "mul": lambda a,b:a*b, "xor": lambda a,b:a^b, "dbl_sum": lambda a,b:2*(a+b),
              "b_minus_a": lambda a,b:b-a, "bitwise_or": lambda a,b:a|b,
              "bitwise_and": lambda a,b:a&b}
    rl, rr, rres, op_name = _op_cfg[q_op]
    lv_v = _dec(q_lv, rl); rv_v = _dec(q_rv, rr)
    if lv_v is None or rv_v is None: return ""
    raw = _ops[op_name](lv_v, rv_v)
    if raw is None: return ""
    # Choose result length: smallest example output length that fits raw's digit count.
    # The shortest valid length encodes the "natural" representation; longer ones zero-pad.
    _ex_lens = sorted({len(str(e["output_value"])) for e in examples
                       if len(str(e["input_value"]))==5 and str(e["input_value"])[2]==q_op
                       and q_op not in _concat})
    _all_lens = sorted({len(str(e["output_value"])) for e in examples})
    _raw_abs = abs(raw)
    _need = len(str(_raw_abs)) + (1 if raw < 0 and _sign.get(q_op) else 0)
    _candidates = _ex_lens or _all_lens or [2,3,4]
    _best = None
    for _rlen in _candidates:
        if _rlen >= _need:
            _best = _rlen
            break
    if _best is None:
        _best = _candidates[-1]
    _out = _enc(raw, _inv, _best, rres, _sign.get(q_op))
    if _out: return _out
    for _rlen in _candidates:
        _out = _enc(raw, _inv, _rlen, rres, _sign.get(q_op))
        if _out: return _out
    return ""
