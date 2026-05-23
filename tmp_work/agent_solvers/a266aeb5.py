def solve(question: str, examples: list) -> str:
    """Cryptarithm with 9-char bijection.

    Bijection: $=3, (=5, ?=1, @=2, [=4, {=8, ]=6, }=9, `=0  (digit 7 unused).
    Per-op config:
      + : (rev_lv=False, rev_rv=True, rev_res=False),  op=abs_diff
      * : (rev_lv=True,  rev_rv=True, rev_res=True),   op=sum_sq = (a+b)^2
      - : (rev_lv=True,  rev_rv=False, rev_res=False), op=add
    Output length matches the longest output observed for that op among examples,
    falling back to the natural digit count.
    """
    _map = {'$': 3, '(': 5, '?': 1, '@': 2, '[': 4, '{': 8, ']': 6, '}': 9, '`': 0}
    _inv = {v: k for k, v in _map.items()}
    _op_cfg = {
        '+': ((False, True, False), 'abs_diff'),
        '*': ((True, True, True), 'sum_sq'),
        '-': ((True, False, False), 'add'),
    }
    _ops = {
        'add': lambda a, b: a + b,
        'abs_diff': lambda a, b: abs(a - b),
        'sum_sq': lambda a, b: (a + b) ** 2,
    }

    if len(question) != 5:
        return ""
    q_lv, q_op, q_rv = question[0:2], question[2], question[3:5]
    if q_op not in _op_cfg:
        return ""

    def _dec(s, rev):
        try:
            ds = [_map[c] for c in s]
        except KeyError:
            return None
        if rev:
            ds = ds[::-1]
        v = 0
        for d in ds:
            v = v * 10 + d
        return v

    def _enc(v, length, rev):
        if v is None or v < 0:
            return None
        s = str(v)
        if len(s) > length:
            return None
        s = s.zfill(length)
        if rev:
            s = s[::-1]
        try:
            return "".join(_inv[int(d)] for d in s)
        except KeyError:
            return None

    (rl, rr, rres), op_name = _op_cfg[q_op]
    lv = _dec(q_lv, rl)
    rv = _dec(q_rv, rr)
    if lv is None or rv is None:
        return ""
    raw = _ops[op_name](lv, rv)
    if raw is None:
        return ""

    # Determine body length from same-op examples; fall back to natural.
    body_lens = []
    seen = set()
    for e in examples:
        iv = str(e.get("input_value", ""))
        ov = str(e.get("output_value", ""))
        if len(iv) == 5 and iv[2] == q_op:
            if len(ov) not in seen:
                seen.add(len(ov))
                body_lens.append(len(ov))
    body_lens.sort(reverse=True)
    nat_len = len(str(raw))

    tried = []
    for cand in body_lens + [nat_len, 2, 3, 4]:
        if cand in tried or cand <= 0:
            continue
        tried.append(cand)
        body = _enc(raw, cand, rres)
        if body is None:
            continue
        return body
    return ""
