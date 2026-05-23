"""Exhaustive search for the cryptarithm 5e95a417."""
import json
import sys
from itertools import permutations

p = json.loads(open('/home/kd/Desktop/proj/kaggle/nemotron/dataset/problems/5e95a417.jsonl').read())
ex = p['examples']

# Examples and Q:
# || : ]?  -> ]$?&    (5 -> 4)
# |? < {|  -> (|      (5 -> 2)
# ?( ` &/  -> ]]{    (5 -> 3)
# Q: $] : ]$ -> ](>?  (5 -> 4)
#
# Op chars: ':', '<', '`'.
# 8 known value chars + '>' in answer = 9 chars total for bij.

def parse_num(s, bij):
    n = 0
    for c in s:
        if c not in bij: return None
        n = n*10 + bij[c]
    return n

def encode(n, bij_inv, target_len=None):
    if n < 0: return None
    if n == 0:
        if 0 not in bij_inv: return None
        s = bij_inv[0]
    else:
        s = ''
        nn = n
        while nn > 0:
            d = nn % 10
            if d not in bij_inv: return None
            s = bij_inv[d] + s
            nn //= 10
    if target_len is not None:
        if len(s) > target_len: return None
        if 0 not in bij_inv: return None
        s = bij_inv[0] * (target_len - len(s)) + s
    return s

# Rich op set
def safe_int(f):
    def g(a, b):
        try:
            r = f(a, b)
            if r is None: return None
            return int(r)
        except: return None
    return g

import math
OPS = {
    'add': safe_int(lambda a,b: a+b),
    'sub': safe_int(lambda a,b: a-b),
    'b_minus_a': safe_int(lambda a,b: b-a),
    'mul': safe_int(lambda a,b: a*b),
    'absdiff': safe_int(lambda a,b: abs(a-b)),
    'floordiv': safe_int(lambda a,b: a//b if b!=0 else None),
    'floordiv_rev': safe_int(lambda a,b: b//a if a!=0 else None),
    'mod': safe_int(lambda a,b: a%b if b!=0 else None),
    'mod_rev': safe_int(lambda a,b: b%a if a!=0 else None),
    'avg_floor': safe_int(lambda a,b: (a+b)//2),
    'avg_ceil': safe_int(lambda a,b: (a+b+1)//2),
    'dbl_sum': safe_int(lambda a,b: 2*(a+b)),
    'half_a': safe_int(lambda a,b: a//2),
    'half_b': safe_int(lambda a,b: b//2),
    'triple_sum': safe_int(lambda a,b: 3*(a+b)),
    'sum_sq': safe_int(lambda a,b: a*a + b*b),
    'diff_sq': safe_int(lambda a,b: a*a - b*b),
    'sq_sum': safe_int(lambda a,b: (a+b)*(a+b)),
    'sq_diff': safe_int(lambda a,b: (a-b)*(a-b)),
    'lcm': safe_int(lambda a,b: (a*b)//math.gcd(a,b) if (a!=0 and b!=0) else 0),
    'gcd': safe_int(lambda a,b: math.gcd(a,b)),
    'a_sq': safe_int(lambda a,b: a*a),
    'b_sq': safe_int(lambda a,b: b*b),
    'det': safe_int(lambda a,b: (a//10)*(b%10) - (a%10)*(b//10)),
    'cross_mul': safe_int(lambda a,b: (a//10)*(b%10) + (a%10)*(b//10)),
    'concat_ab': safe_int(lambda a,b: a*100 + b),  # if both 2 digits
    'concat_ba': safe_int(lambda a,b: b*100 + a),
    'ab_plus_ba': safe_int(lambda a,b: (a*100+b) + (b*100+a)),
    'a_plus_3b': safe_int(lambda a,b: a + 3*b),
    'b_plus_3a': safe_int(lambda a,b: 3*a + b),
    'dig_sum_a': safe_int(lambda a,b: (a//10)+(a%10)),
    'dig_sum_b': safe_int(lambda a,b: (b//10)+(b%10)),
    'dig_sum_ab': safe_int(lambda a,b: (a//10)+(a%10)+(b//10)+(b%10)),
    'dig_prod_a': safe_int(lambda a,b: (a//10)*(a%10)),
    'dig_prod_b': safe_int(lambda a,b: (b//10)*(b%10)),
    'dig_add_m10': safe_int(lambda a,b: ((a//10)+(b//10))%10 * 10 + ((a%10)+(b%10))%10),
    'dig_sub_m10': safe_int(lambda a,b: ((a//10)-(b//10))%10 * 10 + ((a%10)-(b%10))%10),
    'dig_abs_diff': safe_int(lambda a,b: abs((a//10)-(b//10))*10 + abs((a%10)-(b%10))),
    'interleave_ab': safe_int(lambda a,b: (a//10)*1000 + (b//10)*100 + (a%10)*10 + (b%10)),
    'interleave_ba': safe_int(lambda a,b: (b//10)*1000 + (a//10)*100 + (b%10)*10 + (a%10)),
}

TRANSFORMS = [(rl, rr, rrr) for rl in [False, True] for rr in [False, True] for rrr in [False, True]]

# Collect chars
known_chars = set()
op_chars = set()
for e in ex:
    iv, ov = e['input_value'], e['output_value']
    op_chars.add(iv[2])
    for c in iv:
        if c != iv[2]: known_chars.add(c)
    for c in ov: known_chars.add(c)
for c in p['question']:
    if c != p['question'][2]: known_chars.add(c)
op_chars.add(p['question'][2])
known_chars = sorted(known_chars)
print('Known chars:', known_chars, 'OPs:', op_chars)

def try_op_full(op_func, lv_str, rv_str, result_str, bij, transforms):
    rev_lv, rev_rv, rev_result = transforms
    lv = lv_str[::-1] if rev_lv else lv_str
    rv = rv_str[::-1] if rev_rv else rv_str
    a = parse_num(lv, bij)
    b = parse_num(rv, bij)
    if a is None or b is None: return False
    r = op_func(a, b)
    if r is None or r < 0: return False
    bij_inv = {v: k for k, v in bij.items()}
    target_len = len(result_str)
    enc = encode(r, bij_inv, target_len)
    if enc is None: return False
    if rev_result: enc = enc[::-1]
    return enc == result_str

# For each example, find all (op, transform) candidates given a bij.
# But this is expensive. Instead, fix bij for ex1 (mul forces it), then verify ex2/ex3.

# Find all bij,op,transform tuples that satisfy ex1, then filter for ex2 and ex3.

# Start with: For ex1, find all (bij, op_name, transform):
ex1 = ex[0]
ex1_lv, ex1_op, ex1_rv = ex1['input_value'][0:2], ex1['input_value'][2], ex1['input_value'][3:5]
ex1_out = ex1['output_value']

solutions = []
# Quick prefilter: in mul, bij forces a small set. Let's just iterate bij + try ops
# 8 chars to 10 digits = 10!/2 = ~1.8M. Times 40 ops * 8 transforms = too many.
# Better: for each ex1 candidate (op + transform + partial bij), expand.

# Iterate ops + transforms first
ex1_lv_chars = set(ex1_lv) | set(ex1_rv) | set(ex1_out)
ex1_chars = sorted(ex1_lv_chars)
print('Ex1 chars:', ex1_chars)

ex1_valid = []  # list of (op_name, transform, bij_partial)
for op_name, op_func in OPS.items():
    for transforms in TRANSFORMS:
        rev_lv, rev_rv, rev_result = transforms
        lv = ex1_lv[::-1] if rev_lv else ex1_lv
        rv = ex1_rv[::-1] if rev_rv else ex1_rv
        out = ex1_out[::-1] if rev_result else ex1_out
        # Iterate over bijection of ex1_chars to digits
        for digits in permutations(range(10), len(ex1_chars)):
            bij = dict(zip(ex1_chars, digits))
            a = parse_num(lv, bij)
            b = parse_num(rv, bij)
            r = op_func(a, b)
            if r is None or r < 0: continue
            bij_inv = {v: k for k, v in bij.items()}
            enc = encode(r, bij_inv, len(out))
            if enc == out:
                ex1_valid.append((op_name, transforms, bij))

print(f'Ex1 valid (op, transform, bij): {len(ex1_valid)} solutions')
# This might be too many. Limit to print
if len(ex1_valid) > 0:
    by_op = {}
    for op_name, t, bij in ex1_valid:
        by_op[op_name] = by_op.get(op_name, 0) + 1
    print('By op:', by_op)
