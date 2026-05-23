def solve(question: str, examples: list) -> str:
    _map = {'`': 1, '#': 3, '%': 4, '&': 6, '[': 9, ']': 5, '!': 0, '@': 7, '^': 2}
    _inv = {v: k for k, v in _map.items()}
    _op_cfg = {'\\': (True, True, True, 'mul'), '>': (True, True, False, 'add')}
    _concat = {}
    _sign = {}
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
              "concat_ab": lambda a,b:int(f"{a}{b}") if a>=0 and b>=0 else None,
              "concat_ba": lambda a,b:int(f"{b}{a}") if a>=0 and b>=0 else None,
              "rev_a_cat_b": lambda a,b:int(f"{int(str(a)[::-1])}{b}") if a>=0 and b>=0 else None,
              "a_cat_rev_b": lambda a,b:int(f"{a}{int(str(b)[::-1])}") if a>=0 and b>=0 else None,
              "rev_sum": lambda a,b:int(str(a+b)[::-1]) if a+b>=0 else None,
              "first_dig_diff": lambda a,b:abs(int(str(a)[0])-int(str(b)[0])) if a>0 and b>0 else None,
              "cross_mul": lambda a,b:(a//10)*(b//10)+(a%10)*(b%10),
              "cross_mul_r": lambda a,b:(a//10)*(b%10)+(a%10)*(b//10),
              "dig_add_m10": lambda a,b:((a//10+b//10)%10)*10+(a%10+b%10)%10,
              "dig_sub_m10": lambda a,b:((a//10-b//10)%10)*10+(a%10-b%10)%10,
              "dig_abs_diff": lambda a,b:abs(a//10-b//10)*10+abs(a%10-b%10),
              "dig_sum_sum": lambda a,b:(a//10+a%10)+(b//10+b%10),
              "dig_sum_diff": lambda a,b:(a//10+a%10)-(b//10+b%10),
              "dig_prod_sum": lambda a,b:(a//10)*(a%10)+(b//10)*(b%10),
              "dig_prod_diff":lambda a,b:(a//10)*(a%10)-(b//10)*(b%10),
              "det": lambda a,b:(a//10)*(b%10)-(a%10)*(b//10),
              "abs_det": lambda a,b:abs((a//10)*(b%10)-(a%10)*(b//10)),
              "b_minus_a": lambda a,b:b-a, "bitwise_or": lambda a,b:a|b,
              "bitwise_and": lambda a,b:a&b, "pow2_a": lambda a,b:a*a, "pow2_b": lambda a,b:b*b,
              "mod": lambda a,b:a%b if b else None, "floordiv": lambda a,b:a//b if b else None,
              "gcd": lambda a,b: __import__("math").gcd(a,b)}
    rl, rr, rres, op_name = _op_cfg[q_op]
    lv_v = _dec(q_lv, rl); rv_v = _dec(q_rv, rr)
    if lv_v is None or rv_v is None: return ""
    raw = _ops[op_name](lv_v, rv_v)
    if raw is None: return ""
    _nat = len(str(raw)) if raw is not None and raw >= 0 else None
    _ex_lens = sorted({len(str(e["output_value"])) for e in examples
                       if len(str(e["input_value"]))==5 and str(e["input_value"])[2]==q_op
                       and q_op not in _concat}, reverse=True)
    _all_lens = sorted({len(str(e["output_value"])) for e in examples}, reverse=True)
    _try = []
    if _nat is not None: _try.append(_nat)
    for L in (_ex_lens or _all_lens or [2,3,4]):
        if L not in _try: _try.append(L)
    for _rlen in _try:
        _out = _enc(raw, _inv, _rlen, rres, _sign.get(q_op))
        if _out: return _out
    return ""
