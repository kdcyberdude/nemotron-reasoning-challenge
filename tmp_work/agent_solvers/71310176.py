def solve(question: str, examples: list) -> str:
    """Cryptarithm with reverse-coded operands/results and suffix-sign for negatives.

    Derived bijection (verified against all 5 training examples):
      digit map  : # 0 | { 1 | | 2 | $ 3 | : 4 | [ 5 | ] 6 | ) 7 | ^ 8 | / 9

    Per-operator config (rev_lhs, rev_rhs, rev_res, op_fn, suffix_sign):
      '  -> (T, T, T, b - a, suffix "'")   # subtraction; negative→suffix sign
      ?  -> (T, T, T, a * b, None)
      -  -> (T, T, T, a + b, None)

    Output encoding rule:
      * positive  -> reverse(decimal-of-value) using natural length (no zero pad)
      * negative  -> reverse(decimal-of-|value|) natural length + suffix sign char
    """
    if len(question) != 5:
        return ""

    _map = {"#": 0, "{": 1, "|": 2, "$": 3, ":": 4, "[": 5, "]": 6, ")": 7, "^": 8, "/": 9}
    _inv = {v: k for k, v in _map.items()}

    _OP_CFG = {
        "'": (True, True, True, "sub_ba", "'"),
        "?": (True, True, True, "mul",   None),
        "-": (True, True, True, "add",   None),
    }
    _OPS = {
        "sub_ba": lambda a, b: b - a,
        "mul":    lambda a, b: a * b,
        "add":    lambda a, b: a + b,
    }

    def _dec(s, rev):
        try:
            ds = [_map[c] for c in s]
        except KeyError:
            return None
        if rev:
            ds = ds[::-1]
        return ds[0] * 10 + ds[1]

    def _enc_positive_natural(v, rev):
        """Encode non-negative v at natural length (no zero-pad)."""
        if v is None or v < 0:
            return None
        s = str(v)
        if rev:
            s = s[::-1]
        try:
            return "".join(_inv[int(d)] for d in s)
        except KeyError:
            return None

    q_op = question[2]
    if q_op not in _OP_CFG:
        return ""

    rl, rr, rres, op_name, sign_suf = _OP_CFG[q_op]
    lv = _dec(question[0:2], rl)
    rv = _dec(question[3:5], rr)
    if lv is None or rv is None:
        return ""

    raw = _OPS[op_name](lv, rv)
    if raw is None:
        return ""

    if raw < 0:
        if sign_suf is None:
            # Operator can't encode negatives; fall back to absolute magnitude
            pos = _enc_positive_natural(abs(raw), rres)
            return pos or ""
        pos = _enc_positive_natural(abs(raw), rres)
        return (pos + sign_suf) if pos is not None else ""
    return _enc_positive_natural(raw, rres) or ""
