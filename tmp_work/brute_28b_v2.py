#!/usr/bin/env python3
"""Brute force search for 28b0ff48: per-operator search."""
import itertools
import math

examples = [
    ("/'+|#", "\"/"),
    ("(?-('", "'"),
    ("^\"*'#", "/]|("),
]
q_input = "|^-^^"
q_ans = "']"

def parse(s):
    return s[0:2], s[2], s[3:5]

parsed = [(parse(iv), ov) for iv, ov in examples]


OPS = {
    'add': lambda a,b: a+b,
    'sub': lambda a,b: a-b,
    'mul': lambda a,b: a*b,
    'abs_diff': lambda a,b: abs(a-b),
    'b_minus_a': lambda a,b: b-a,
    'concat_ab': lambda a,b: int(f"{a:02d}{b:02d}") if a>=0 and b>=0 else None,
    'concat_ba': lambda a,b: int(f"{b:02d}{a:02d}") if a>=0 and b>=0 else None,
    'pow2_a': lambda a,b: a*a,
    'pow2_b': lambda a,b: b*b,
    'cross_mul': lambda a,b: (a//10)*(b//10) + (a%10)*(b%10),
    'cross_mul_r': lambda a,b: (a//10)*(b%10) + (a%10)*(b//10),
    'mul_p1': lambda a,b: a*b + 1,
    'mul_m1': lambda a,b: a*b - 1,
    'add_p1': lambda a,b: a+b+1,
    'add_m1': lambda a,b: a+b-1,
    'mul_pa': lambda a,b: a*b + a,
    'mul_pb': lambda a,b: a*b + b,
    'mul_ma': lambda a,b: a*b - a,
    'mul_mb': lambda a,b: a*b - b,
    'a2_p_b': lambda a,b: a*a + b,
    'a2_m_b': lambda a,b: a*a - b,
    'b2_p_a': lambda a,b: b*b + a,
    'b2_m_a': lambda a,b: b*b - a,
    'a_p_b_sq': lambda a,b: (a+b)**2,
    'a_m_b_sq': lambda a,b: (a-b)**2,
    'xor': lambda a,b: a ^ b,
    'bitwise_or': lambda a,b: a | b,
    'bitwise_and': lambda a,b: a & b,
    'dig_xor': lambda a,b: (a//10 ^ b//10)*10 + (a%10 ^ b%10),
    'dig_or': lambda a,b: (a//10 | b//10)*10 + (a%10 | b%10),
    'dig_and': lambda a,b: (a//10 & b//10)*10 + (a%10 & b%10),
    'b_floordiv_a': lambda a,b: b // a if a != 0 else None,
    'a_floordiv_b': lambda a,b: a // b if b != 0 else None,
    'b_mod_a': lambda a,b: b % a if a != 0 else None,
    'a_mod_b': lambda a,b: a % b if b != 0 else None,
    'gcd': lambda a,b: math.gcd(a,b),
    'dbl_sum': lambda a,b: 2*(a+b),
    'rev_sum': lambda a,b: int(str(a+b)[::-1]) if a+b>=0 else None,
    'prod_digits': lambda a,b: (a//10)*(a%10)*(b//10)*(b%10),
    'avg_floor': lambda a,b: (a+b)//2,
}

TRANSFORMS = list(itertools.product([False, True], repeat=3))


def dec(s, mapping, rev=False):
    try:
        ds = [mapping[c] for c in s]
    except KeyError:
        return None
    if rev: ds = ds[::-1]
    if len(ds) == 1: return ds[0]
    if len(ds) == 2: return ds[0]*10 + ds[1]
    return None


def enc(v, inv, length, rev=False, sign_char=None):
    if v is None: return None
    if v < 0:
        if sign_char and length > 1:
            pos = enc(abs(v), inv, length - 1, rev)
            if pos is not None: return sign_char + pos
        return None
    s = str(v)
    if len(s) > length: return None
    s = s.zfill(length)
    if rev: s = s[::-1]
    try:
        return ''.join(inv[int(d)] for d in s)
    except KeyError: return None


def enum_partials(lv, rv, res, op_name, rl, rr, rres, sign_chars=()):
    op_fn = OPS[op_name]
    rb = res
    neg = False
    sign_char = None
    if res and res[0] in sign_chars:
        neg = True
        sign_char = res[0]
        rb = res[1:]
    if not rb:
        return []
    rlen = len(rb)
    out = []
    for L in range(100):
        ld0, ld1 = (L % 10, L // 10) if rl else (L // 10, L % 10)
        if lv[0] == lv[1] and ld0 != ld1:
            continue
        for R in range(100):
            rd0, rd1 = (R % 10, R // 10) if rr else (R // 10, R % 10)
            if rv[0] == rv[1] and rd0 != rd1:
                continue
            try:
                raw = op_fn(L, R)
            except Exception:
                continue
            if raw is None: continue
            if neg:
                if raw >= 0: continue
                raw = abs(raw)
            elif raw < 0: continue
            raw_s = str(raw)
            if len(raw_s) > rlen: continue
            raw_s = raw_s.zfill(rlen)
            if rres: raw_s = raw_s[::-1]
            p = {}
            ok = True
            for sym, dig in ((lv[0], ld0), (lv[1], ld1), (rv[0], rd0), (rv[1], rd1)):
                if sym in p:
                    if p[sym] != dig: ok = False; break
                else: p[sym] = dig
            if not ok: continue
            for sym, dc in zip(rb, raw_s):
                dig = int(dc)
                if sym in p:
                    if p[sym] != dig: ok = False; break
                else: p[sym] = dig
            if not ok: continue
            # Bijection
            seen = {}
            ok2 = True
            for sym, dig in p.items():
                if dig in seen and seen[dig] != sym: ok2 = False; break
                seen[dig] = sym
            if not ok2: continue
            out.append((dict(p), sign_char))
    return out


def merge(a, b):
    result = dict(a)
    inv = {v: k for k, v in a.items()}
    for sym, dig in b.items():
        if sym in result:
            if result[sym] != dig: return None
        else:
            if dig in inv and inv[dig] != sym: return None
            result[sym] = dig
            inv[dig] = sym
    return result


# Each example has 1 op, with op_q for question.
# Find: for each (op_name_per_op_sym, transform_per_op_sym), partials per example, merged across.
# Then test on question.

# Plan: enumerate per-example (op_name, transform) options & partials.
# Group by op_sym (+, -, *). Each op_sym has 1 example here.
# For + : try each (op_name, tr) → partials1
# For - : try each (op_name, tr) → partials2 (this must match the question op)
# For * : try each (op_name, tr) → partials3
# For each combo: merge & check question matches.

all_partials = {}  # op_sym -> list of (op_name, tr, partials_list)
for (lv, op_sym, rv), res in parsed:
    options = []
    for op_name in OPS:
        for tr in TRANSFORMS:
            rl, rr, rres = tr
            ps = enum_partials(lv, rv, res, op_name, rl, rr, rres)
            if ps:
                options.append((op_name, tr, ps))
    all_partials[op_sym] = options
    print(f"op '{op_sym}': {len(options)} configs, total partials = {sum(len(o[2]) for o in options)}")


# Q op = '-', so first iterate over '-' configs (constraint from question)
# But the only constraint from the q is that mapping + op gives ']
# We don't know ']' yet — well we have q_ans for validating but solver doesn't.
# Actually since this is the solver code, it should derive answer independently.

# But we have q_ans to validate locally.
# Let me find any merge that gives consistent bijection.
sols_found = []
plus_ops = all_partials['+']
sub_ops = all_partials['-']
star_ops = all_partials['*']

cnt = 0
for op1_name, tr1, ps1 in plus_ops:
    rl1, rr1, rres1 = tr1
    for op2_name, tr2, ps2 in sub_ops:
        rl2, rr2, rres2 = tr2
        for op3_name, tr3, ps3 in star_ops:
            rl3, rr3, rres3 = tr3
            for p1, _ in ps1:
                for p2, _ in ps2:
                    m12 = merge(p1, p2)
                    if m12 is None: continue
                    for p3, _ in ps3:
                        m = merge(m12, p3)
                        if m is not None:
                            cnt += 1
                            # Try question with op2 (which is '-')
                            lvq, ops, rvq = qp = parse(q_input)
                            La = dec(lvq, m, rl2)
                            Rb = dec(rvq, m, rr2)
                            if La is None or Rb is None: continue
                            try:
                                v = OPS[op2_name](La, Rb)
                            except Exception:
                                continue
                            ans_str = enc(v, {vv:kk for kk,vv in m.items()}, len(q_ans), rres2)
                            if ans_str == q_ans:
                                sols_found.append((op1_name, tr1, op2_name, tr2, op3_name, tr3, dict(m)))
                                print(f"FOUND #{len(sols_found)}: + = {op1_name}/{tr1}, - = {op2_name}/{tr2}, * = {op3_name}/{tr3}")
                                print(f"  m = {m}")
                                if len(sols_found) >= 5:
                                    break
                        if len(sols_found) >= 5: break
                    if len(sols_found) >= 5: break
                if len(sols_found) >= 5: break
            if len(sols_found) >= 5: break
        if len(sols_found) >= 5: break
    if len(sols_found) >= 5: break

print(f"\nTotal merges considered: {cnt}, solutions matching q ans: {len(sols_found)}")
