"""Approach 3: Maybe Q uses a DIFFERENT op than ex1, even though both have ':' symbol.
That doesn't make sense - the op symbol IS the op.

OR: Maybe the bijection mapping changes per example/question (not stable). That doesn't make sense for cryptarithm.

OR: The result depends not only on op but also on operand positions and op interpretation.

Let me look at ex1 with a different lens.
Ex1: || : ]? = ]$?&  (5 chars in, 4 chars out)
Maybe the output is NOT the result of a math op, but a SUBSTITUTION rule.

For instance: replace each char in input by another char? Let me see:
||:]?  -> ]$?&  (5 -> 4 chars, can't be substitution)

Or, transform input to output by some rule:
||:]? -> ]$?& : drop first char? || -> $? (incorrect)

Or shifted/permuted:
input: |, |, :, ], ?
output: ], $, ?, &
What if positions 0,1,2,3,4 of input map to output positions?
out[0] = ] = input[3], out[1] = $ = ?, out[2] = ? = input[4], out[3] = & = ?
output[1] = $ which is not in input at all
input: |, |, :, ], ?
Doesn't easily match positional.

OR: the actual mapping is per-OPERATOR not per-PROBLEM. So Q with op ':' should follow ex1's op,
but maybe with a SPECIFIC transform. Let me ALSO allow the answer length to be variable.

Or maybe the answer encoding has unique chars per digit (no leading zero pad). What if the
result is encoded with leading char != bij_inv[0]?

Actually one more idea: maybe the result is in a different base. Like base-11 or base-12?
With 11 distinct chars total, base 11 perhaps.
"""
import json
import math
from itertools import permutations

p = json.loads(open('/home/kd/Desktop/proj/kaggle/nemotron/dataset/problems/5e95a417.jsonl').read())

# Try: bijection over 9 chars to 9 of 10 digits, OR 11 chars (including ops) to 11 distinct values
# in BASE 11.

# Base 11 means digits 0..10 and we need 11 distinct chars mapped.
# Total chars in problem: 12 (9 value + 3 ops). Too many for base 11.

# Maybe ops are EXCLUDED from bijection and value chars are 9 -> base 10. OK same as before.

# Let me actually verify my parsing of the question.

# Question: '$]:]$' has 5 chars. LV=$], op=:, RV=]$.
# Brute_fast found that ':' was forced to be mul and bij forced for ex1.
# But it CAPPED the search at 5000 solutions for '<' and '`'.
# Maybe with a different bij that satisfies '<' = avg_floor and '`' = det,
# ':' could be a DIFFERENT operation.

# Let me search: for each (op_for_:, op_for_<, op_for_`, bij), check all 3 examples are consistent.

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

def safe_int(f):
    def g(a, b):
        try:
            r = f(a, b)
            if r is None: return None
            return int(r)
        except: return None
    return g

# Use richer op set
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
    'concat_ab': safe_int(lambda a,b: a*100 + b),
    'concat_ba': safe_int(lambda a,b: b*100 + a),
    'ab_plus_ba': safe_int(lambda a,b: (a*100+b) + (b*100+a)),
    'ab_minus_ba': safe_int(lambda a,b: (a*100+b) - (b*100+a)),
    'a_plus_3b': safe_int(lambda a,b: a + 3*b),
    'b_plus_3a': safe_int(lambda a,b: 3*a + b),
    'a_plus_2b': safe_int(lambda a,b: a + 2*b),
    'b_plus_2a': safe_int(lambda a,b: 2*a + b),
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

# Examine the question result more carefully:
# Q: $] : ]$ -> ](>?
# With bij from brute_fast: $=1, ]=0
# Q LV = 10, Q RV = 01 = 1
# Target encoded as ](>?: bij[]] = 0, bij[(] = 8 (from brute_fast bij), bij[?] = 3
# Target = 0,8,>,3 = 803 + 10*bij[>]

# If '>' = 6: target = 863
# If '>' = 9: target = 893

# What op gives 10 op 1 = 863 or 893?
# 10*1 = 10. 10 squared = 100. 10+1=11.
# Maybe op is concat with formula: a*100 + b = 1001? No, output is 803/893
# Maybe op is a*100 - some constant?
# 1000 - 137 = 863, 1000 - 107 = 893
# Hmm a*b*86.3 doesn't work as integer

# Brute approach: I have known bij parts. Try all (op for ':') and verify Q matches.

bij_known = {'$':1, '&':2, '?':3, ']':0, '|':4, '(':8, '{':5, '/':7}
# We've assumed '>' = 6 or 9 (unused)

# But this fixes the bij. Maybe the bij is DIFFERENT and ex1 doesn't use mul.
# Let me try ALL (op, transform) for the THREE examples simultaneously over ALL bij.

# 8 chars (no '>' since '>' only in answer). Permutations(10, 8) = 1.8M
# Times 8 transforms^3 * 40 ops^3 = way too many.
#
# Smarter: for each bij (1.8M), check if there's SOME (op, transform) per example.

from itertools import permutations
chars_8 = sorted(set('$&(/?]{|'))

# First, precompute the ex2 and ex3 acceptable (op, transform) for each bij quickly.

def ex_compatible_ops_for_bij(bij, lv_str, rv_str, ov):
    """Return list of (op_name, transform) compatible with bij."""
    bij_inv = {v: k for k, v in bij.items()}
    out = []
    for op_name, op_func in OPS.items():
        for t in TRANSFORMS:
            rl, rr, rrr = t
            lv = lv_str[::-1] if rl else lv_str
            rv = rv_str[::-1] if rr else rv_str
            a = parse_num(lv, bij)
            b = parse_num(rv, bij)
            r = op_func(a, b)
            if r is None: continue
            enc = encode(r, bij_inv, len(ov))
            if enc is None: continue
            if rrr: enc = enc[::-1]
            if enc == ov:
                out.append((op_name, t))
    return out

# Search
count = 0
found = []
for digits in permutations(range(10), 8):
    bij = dict(zip(chars_8, digits))
    # Check ex1, ex2, ex3 each have at least one (op, transform)
    ex1_ops = ex_compatible_ops_for_bij(bij, '||', ']?', ']$?&')
    if not ex1_ops: continue
    ex2_ops = ex_compatible_ops_for_bij(bij, '|?', '{|', '(|')
    if not ex2_ops: continue
    ex3_ops = ex_compatible_ops_for_bij(bij, '?(', '&/', ']]{')
    if not ex3_ops: continue
    # Q uses ex1's op (same ':' symbol)
    # Try each compatible (op, transform) for ex1 and compute Q.
    free_digs = set(range(10)) - set(digits)
    for op_name, t in ex1_ops:
        rl, rr, rrr = t
        qlv = '$]'[::-1] if rl else '$]'
        qrv = ']$'[::-1] if rr else ']$'
        qa = parse_num(qlv, bij); qb = parse_num(qrv, bij)
        op_func = OPS[op_name]
        qr = op_func(qa, qb)
        if qr is None: continue
        # Try encoding with '>' mapping to free digit
        bij_inv = {v: k for k, v in bij.items()}
        for fd in free_digs:
            bij_inv_full = dict(bij_inv); bij_inv_full[fd] = '>'
            enc_q = encode(qr, bij_inv_full, 4)
            if enc_q is None: continue
            if rrr: enc_q = enc_q[::-1]
            if enc_q == '](>?':
                found.append((bij, op_name, t, fd, ex2_ops[0], ex3_ops[0]))
                if len(found) <= 30:
                    print(f'bij={dict(sorted(bij.items()))} op1={op_name} t={t} >={fd}, ex2_first={ex2_ops[0]} ex3_first={ex3_ops[0]}')
    count += 1
    if count % 50000 == 0:
        print(f'  ... {count} bijs checked, found={len(found)}')

print(f'Total found: {len(found)}')
