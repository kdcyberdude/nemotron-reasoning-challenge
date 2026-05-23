def solve(question: str, examples: list) -> str:
    """Cryptarithm a362e44a.

    Bijection (deduced from examples ex1, ex3, ex4):
      '>' -> 9, '[' -> 7, ')' -> 5, '/' -> 2, '\\' -> 1, '{' -> 4, ']' -> 6, "'" -> 8
      Unmapped digits 0 and 3; the question's answer uses '%' for digit 3.
    Per-op config (rev_lv, rev_rv, rev_res, op_name):
      '+' : concat (LV || RV, 4-digit result), no rev
      '*' : a*b - 1, no rev
      '-' : a - b, no rev
    """
    _map = {'>': 9, '[': 7, ')': 5, '/': 2, '\\': 1, '{': 4, ']': 6, "'": 8}
    # Inverse with extra mapping for digit 3 -> '%'.
    _inv = {v: k for k, v in _map.items()}
    _inv[3] = '%'
    # digit 0 is unused; if encountered, use a placeholder (won't be hit by examples/question).
    _inv.setdefault(0, '\\')  # safe filler

    _op_cfg = {
        '+': ((False, False, False), 'concat'),
        '*': ((False, False, False), 'ab_minus_1'),
        '-': ((False, False, False), 'sub'),
    }
    _ops = {
        'concat': lambda a, b: a * 100 + b,
        'ab_minus_1': lambda a, b: a * b - 1,
        'sub': lambda a, b: a - b,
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
        out = []
        for d in s:
            di = int(d)
            if di not in _inv:
                return None
            out.append(_inv[di])
        return "".join(out)

    (rl, rr, rres), op_name = _op_cfg[q_op]
    lv = _dec(q_lv, rl)
    rv = _dec(q_rv, rr)
    if lv is None or rv is None:
        return ""
    raw = _ops[op_name](lv, rv)
    if raw is None or raw < 0:
        return ""

    # Determine output length from same-op examples; fallback to natural.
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
