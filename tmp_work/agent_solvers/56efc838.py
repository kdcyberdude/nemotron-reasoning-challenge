def solve(question: str, examples: list) -> str:
    """Cipher: 10-char bijection; ops: ' = sub (with trailing-op marker), * = mul, " = add.

    All ops use transform (rev_lv=True, rev_rv=True, rev_res=True).
    For op ' the result string has a literal trailing "'" character appended after the digits.
    """
    _map = {'#': 7, '$': 5, '&': 9, '(': 2, ')': 4, '>': 0, '?': 8, '\\': 3, '|': 1, '}': 6}
    _inv = {v: k for k, v in _map.items()}
    # op_char -> (rev_lv, rev_rv, rev_res, op_name)
    _op_cfg = {
        "'": (True, True, True, "sub"),
        "*": (True, True, True, "mul"),
        '"': (True, True, True, "add"),
    }
    _ops = {
        "add": lambda a, b: a + b,
        "sub": lambda a, b: a - b,
        "mul": lambda a, b: a * b,
    }

    if len(question) != 5:
        return ""
    q_op = question[2]
    if q_op not in _op_cfg:
        return ""
    q_lv, q_rv = question[0:2], question[3:5]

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

    rl, rr, rres, op_name = _op_cfg[q_op]
    lv = _dec(q_lv, rl)
    rv = _dec(q_rv, rr)
    if lv is None or rv is None:
        return ""
    raw = _ops[op_name](lv, rv)
    if raw is None:
        return ""

    # Determine body length(s) to try, from examples of same op (strip trailing op-char marker)
    body_lens = []
    seen = set()
    for e in examples:
        iv = str(e.get("input_value", ""))
        ov = str(e.get("output_value", ""))
        if len(iv) == 5 and iv[2] == q_op:
            body = ov[:-1] if ov.endswith(q_op) else ov
            if len(body) not in seen:
                seen.add(len(body))
                body_lens.append(len(body))
    if not body_lens:
        # fallback to any example output lengths
        for e in examples:
            ov = str(e.get("output_value", ""))
            if len(ov) and len(ov) not in seen:
                seen.add(len(ov))
                body_lens.append(len(ov))
    body_lens.sort(reverse=True)

    # Check if ALL training results for q_op carry the trailing-op marker
    op_examples = [str(e["output_value"]) for e in examples
                   if len(str(e.get("input_value", ""))) == 5
                   and str(e["input_value"])[2] == q_op]
    needs_trailing = (len(op_examples) > 0 and all(o.endswith(q_op) for o in op_examples))

    # Try the natural length first (raw's digit count), then example-based lengths
    nat_len = len(str(raw))
    tried = []
    for cand in [nat_len] + list(body_lens) + [2, 3, 4]:
        if cand in tried:
            continue
        tried.append(cand)
        body = _enc(raw, cand, rres)
        if body is None:
            continue
        return body + q_op if needs_trailing else body
    return ""
