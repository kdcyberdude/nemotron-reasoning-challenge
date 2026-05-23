def solve(question: str, examples: list) -> str:
    _map = {'(': 2, '/': 0, ':': 5, '?': 3, '`': 6, '&': 9, '<': 7, '[': 8, '{': 4, '|': 1}
    _inv = {v: k for k, v in _map.items()}
    _op_cfg = {'}': (True, True, True, 'sub'), '$': (True, True, True, 'mul')}
    _concat = {}
    _sign = {'}': '}'}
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
    import math as _m
    _ops = {
        "add": lambda a,b: a+b, "sub": lambda a,b: a-b, "abs_diff": lambda a,b: abs(a-b),
        "mul": lambda a,b: a*b, "xor": lambda a,b: a^b, "dbl_sum": lambda a,b: 2*(a+b),
        "b_minus_a": lambda a,b: b-a, "bitwise_or": lambda a,b: a|b, "bitwise_and": lambda a,b: a&b,
        "avg_floor": lambda a,b: (a+b)//2,
        "mod": lambda a,b: a%b if b else None, "b_mod_a": lambda a,b: b%a if a else None,
        "floordiv": lambda a,b: a//b if b else None, "b_floordiv_a": lambda a,b: b//a if a else None,
        "pow2_a": lambda a,b: a*a, "pow2_b": lambda a,b: b*b,
        "gcd": lambda a,b: _m.gcd(a,b),
        "lcm": lambda a,b: a*b//_m.gcd(a,b) if a>0 and b>0 else None,
        "cross_mul": lambda a,b: (a//10)*(b//10)+(a%10)*(b%10),
        "cross_mul_r": lambda a,b: (a//10)*(b%10)+(a%10)*(b//10),
        "det": lambda a,b: (a//10)*(b%10)-(a%10)*(b//10),
        "abs_det": lambda a,b: abs((a//10)*(b%10)-(a%10)*(b//10)),
        "dig_add_m10": lambda a,b: ((a//10+b//10)%10)*10+(a%10+b%10)%10,
        "dig_sub_m10": lambda a,b: ((a//10-b//10)%10)*10+(a%10-b%10)%10,
        "dig_abs_diff": lambda a,b: abs(a//10-b//10)*10+abs(a%10-b%10),
        "dig_sum_sum": lambda a,b: (a//10+a%10)+(b//10+b%10),
        "dig_sum_diff": lambda a,b: (a//10+a%10)-(b//10+b%10),
        "dig_prod_sum": lambda a,b: (a//10)*(a%10)+(b//10)*(b%10),
        "dig_prod_diff": lambda a,b: (a//10)*(a%10)-(b//10)*(b%10),
        "dig_xor": lambda a,b: ((a//10)^(b//10))*10+((a%10)^(b%10)),
        "dig_or": lambda a,b: ((a//10)|(b//10))*10+((a%10)|(b%10)),
        "dig_and": lambda a,b: ((a//10)&(b//10))*10+((a%10)&(b%10)),
        "prod_digits": lambda a,b: (a//10)*(a%10)*(b//10)*(b%10),
        "dig_sum_product": lambda a,b: (a//10+a%10)*(b//10+b%10),
        "lrot_a": lambda a,b: (a%10)*10+(a//10), "rrot_a": lambda a,b: (a//10)+(a%10)*10,
        "lrot_b": lambda a,b: (b%10)*10+(b//10), "rrot_b": lambda a,b: (b//10)+(b%10)*10,
        "concat_ab": lambda a,b: int(f"{a}{b}") if a>=0 and b>=0 else None,
        "concat_ba": lambda a,b: int(f"{b}{a}") if a>=0 and b>=0 else None,
        "rev_a_cat_b": lambda a,b: int(f"{int(str(a)[::-1])}{b}") if a>=0 and b>=0 else None,
        "a_cat_rev_b": lambda a,b: int(f"{a}{int(str(b)[::-1])}") if a>=0 and b>=0 else None,
        "rev_sum": lambda a,b: int(str(a+b)[::-1]) if a+b>=0 else None,
        "first_dig_diff": lambda a,b: abs(int(str(a)[0])-int(str(b)[0])) if a>0 and b>0 else None,
        "interleave_ab": lambda a,b: (a//10)*1000+(b//10)*100+(a%10)*10+(b%10),
        "interleave_ba": lambda a,b: (b//10)*1000+(a//10)*100+(b%10)*10+(a%10),
        "rev_concat_a": lambda a,b: (a%10)*100+(a//10)*10+b%10,
        "ab_plus_ba": lambda a,b: a*100+b+b*100+a,
        "max": lambda a,b: max(a,b), "min": lambda a,b: min(a,b),
        "a_plus_2b": lambda a,b: a+2*b, "2a_plus_b": lambda a,b: 2*a+b,
        "a_minus_2b": lambda a,b: a-2*b, "2a_minus_b": lambda a,b: 2*a-b,
        "b_minus_2a": lambda a,b: b-2*a, "2b_minus_a": lambda a,b: 2*b-a,
        "3a": lambda a,b: 3*a, "3b": lambda a,b: 3*b,
        "4a": lambda a,b: 4*a, "4b": lambda a,b: 4*b,
        "ab_plus_a": lambda a,b: a*b+a, "ab_plus_b": lambda a,b: a*b+b,
        "ab_minus_a": lambda a,b: a*b-a, "ab_minus_b": lambda a,b: a*b-b,
        "a2_plus_b": lambda a,b: a*a+b, "b2_plus_a": lambda a,b: b*b+a,
        "a2_minus_b": lambda a,b: a*a-b, "b2_minus_a": lambda a,b: b*b-a,
        "a2_plus_b2": lambda a,b: a*a+b*b, "a2_minus_b2": lambda a,b: a*a-b*b,
        "sum_sq": lambda a,b: (a+b)**2, "diff_sq": lambda a,b: (a-b)**2,
        "mul_dig1_a": lambda a,b: (a//10)*b, "mul_dig0_a": lambda a,b: (a%10)*b,
        "mul_dig1_b": lambda a,b: a*(b//10), "mul_dig0_b": lambda a,b: a*(b%10),
        "mul_plus_sum": lambda a,b: a*b+a+b, "mul_minus_sum": lambda a,b: a*b-a-b,
        "half_a": lambda a,b: a//2, "half_b": lambda a,b: b//2,
        "triple_sum": lambda a,b: 3*(a+b),
        "apb_m10": lambda a,b: (a+b)%10, "ab_m100": lambda a,b: (a*b)%100,
        "sum_mod10_x10": lambda a,b: ((a+b)%10)*10,
        "diff_abs_sum": lambda a,b: abs(a-b)+a+b,
        "max_minus_min": lambda a,b: max(a,b)-min(a,b),
    }
    rl, rr, rres, op_name = _op_cfg[q_op]
    lv_v = _dec(q_lv, rl); rv_v = _dec(q_rv, rr)
    if lv_v is None or rv_v is None: return ""
    _fn = _ops.get(op_name)
    if _fn is None: return ""
    raw = _fn(lv_v, rv_v)
    if raw is None: return ""
    _sign_set = set(_sign.values())
    def _val_len(s):
        return len(s)-1 if (s and s[0] in _sign_set) else len(s)
    _ex_lens = sorted({_val_len(str(e["output_value"])) for e in examples
                       if len(str(e["input_value"]))==5 and str(e["input_value"])[2]==q_op
                       and q_op not in _concat})
    _all_lens = sorted({_val_len(str(e["output_value"])) for e in examples})
    _sign_char = _sign.get(q_op)
    for _vl in (_ex_lens or _all_lens or [2,3,4]):
        _rlen = _vl+1 if raw < 0 else _vl
        _out = _enc(raw, _inv, _rlen, rres, _sign_char)
        if _out: return _out
    return ""
