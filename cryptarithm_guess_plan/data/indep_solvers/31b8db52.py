def solve(question: str, examples: list) -> str:
    """TT decode: '-' = rsub (b-a) with sign-prefix; '+' = add+1; '*' = mul.
    Shared transform (rL=F, rR=F, rO=F) across all operators.
    """
    _map = {
        "%": 0,
        "'": 3,
        "(": 9,
        ")": 7,
        ":": 6,
        "<": 5,
        "?": 4,
        "[": 8,
        "{": 2,
        "|": 1,
    }
    _inv = {v: k for k, v in _map.items()}
    _op_cfg = {
        "-": (False, False, False, "rsub"),
        "+": (False, False, False, "add1"),
        "*": (False, False, False, "mul"),
    }
    _ops = {
        "rsub": lambda a, b: b - a,
        "add1": lambda a, b: a + b + 1,
        "mul": lambda a, b: a * b,
    }

    if len(question) != 5:
        return ""
    q_op = question[2]
    q_lv, q_rv = question[0:2], question[3:5]

    def _dec(s, rev=False):
        try:
            ds = [_map[c] for c in s]
        except KeyError:
            return None
        if rev:
            ds = ds[::-1]
        return ds[0] * 10 + ds[1]

    def _enc(v, length, rev=False, sign=None):
        if v is None:
            return None
        if v < 0:
            if not sign:
                return None
            s = str(-v).zfill(length - 1)
            if len(s) != length - 1:
                return None
            if rev:
                s = s[::-1]
            try:
                return sign + "".join(_inv[int(d)] for d in s)
            except KeyError:
                return None
        s = str(v).zfill(length)
        if len(s) != length:
            return None
        if rev:
            s = s[::-1]
        try:
            return "".join(_inv[int(d)] for d in s)
        except KeyError:
            return None

    if q_op not in _op_cfg:
        return ""
    rL, rR, rO, sem = _op_cfg[q_op]
    lv, rv = _dec(q_lv, rL), _dec(q_rv, rR)
    if lv is None or rv is None:
        return ""
    raw = _ops[sem](lv, rv)
    sign = q_op if raw < 0 else None
    ex_lens = sorted(
        {
            len(str(e["output_value"]))
            for e in examples
            if len(str(e["input_value"])) == 5 and str(e["input_value"])[2] == q_op
        },
        reverse=True,
    )
    # If no examples match q_op, try the natural digit count first (no leading-zero pad)
    nat_len = len(str(abs(raw))) + (1 if raw < 0 else 0)
    candidates = sorted(ex_lens) if ex_lens else [nat_len, 2, 3, 4, 5]
    for rlen in candidates:
        out = _enc(raw, rlen, rO, sign)
        if out:
            return out
    return ""
