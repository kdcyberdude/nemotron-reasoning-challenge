"""Try various ex1 ops and explore Q answers more broadly.

Key insight: '>' is in the answer but NOT in any example. So '>' represents a
digit that doesn't appear in any example, and we need to discover what digit it
represents and which op produces the right result.

Q: $] : ]$ where bij is forced if ':' = mul.
But we got a wrong answer. Let me try OTHER ops for ':' with potentially DIFFERENT bijections.
"""
import json
import math
from itertools import permutations

p = json.loads(open('/home/kd/Desktop/proj/kaggle/nemotron/dataset/problems/5e95a417.jsonl').read())
ex = p['examples']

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

# Ex1 has chars: |, ], ?, $, &  (5 chars from input+output) - DOES NOT include ( or {
# Ex2 adds: (, {
# Ex3 adds: /
# Q adds: > (in answer)
# Total known: 8 chars + > = 9 chars

# Strategy: Iterate over (op_for_ex1, transform_for_ex1), iterate bij for ex1 chars only.
# For each valid (op, transform, bij_partial), extend bij to ex2 chars and check ex2 with any op.
# Then extend to ex3 chars and check ex3 with any op.
# Once all 3 examples valid, compute Q with the ex1's (op, transform).

# Tally Q answers.
ex1_chars = ['|', ']', '?', '$', '&']
ex2_new = ['(', '{']
ex3_new = ['/']

ans_count = {}
total = 0

# Iterate ex1's op and transform first
for op1_name, op1_func in OPS.items():
    for t1 in TRANSFORMS:
        rev_lv1, rev_rv1, rev_r1 = t1
        # Iterate bij for ex1_chars
        for digits in permutations(range(10), len(ex1_chars)):
            bij = dict(zip(ex1_chars, digits))
            bij_inv = {v: k for k, v in bij.items()}
            lv = '||'[::-1] if rev_lv1 else '||'
            rv = ']?'[::-1] if rev_rv1 else ']?'
            a = parse_num(lv, bij); b = parse_num(rv, bij)
            r = op1_func(a, b)
            if r is None: continue
            enc = encode(r, bij_inv, len(']$?&'))
            if enc is None: continue
            if rev_r1: enc = enc[::-1]
            if enc != ']$?&': continue
            # ex1 OK. Now extend to ex2 chars
            free_digs = set(range(10)) - set(digits)
            for ex2_digs in permutations(free_digs, len(ex2_new)):
                bij2 = dict(bij)
                for c, d in zip(ex2_new, ex2_digs): bij2[c] = d
                bij_inv2 = {v: k for k, v in bij2.items()}
                # Check ex2
                ex2_ok = False
                for op2_name, op2_func in OPS.items():
                    for t2 in TRANSFORMS:
                        rev_lv, rev_rv, rev_r = t2
                        lv2 = '|?'[::-1] if rev_lv else '|?'
                        rv2 = '{|'[::-1] if rev_rv else '{|'
                        a2 = parse_num(lv2, bij2); b2 = parse_num(rv2, bij2)
                        r2 = op2_func(a2, b2)
                        if r2 is None: continue
                        enc2 = encode(r2, bij_inv2, len('(|'))
                        if enc2 is None: continue
                        if rev_r: enc2 = enc2[::-1]
                        if enc2 == '(|':
                            ex2_ok = True; break
                    if ex2_ok: break
                if not ex2_ok: continue

                # Extend to ex3
                free_digs2 = set(range(10)) - set(bij2.values())
                for ex3_digs in permutations(free_digs2, len(ex3_new)):
                    bij3 = dict(bij2)
                    for c, d in zip(ex3_new, ex3_digs): bij3[c] = d
                    bij_inv3 = {v: k for k, v in bij3.items()}
                    # Check ex3
                    ex3_ok = False
                    for op3_name, op3_func in OPS.items():
                        for t3 in TRANSFORMS:
                            rev_lv, rev_rv, rev_r = t3
                            lv3 = '?('[::-1] if rev_lv else '?('
                            rv3 = '&/'[::-1] if rev_rv else '&/'
                            a3 = parse_num(lv3, bij3); b3 = parse_num(rv3, bij3)
                            r3 = op3_func(a3, b3)
                            if r3 is None: continue
                            enc3 = encode(r3, bij_inv3, len(']]{'))
                            if enc3 is None: continue
                            if rev_r: enc3 = enc3[::-1]
                            if enc3 == ']]{':
                                ex3_ok = True; break
                        if ex3_ok: break
                    if not ex3_ok: continue

                    # All 3 examples OK. Compute Q with ex1's op and transform
                    qlv = '$]'[::-1] if rev_lv1 else '$]'
                    qrv = ']$'[::-1] if rev_rv1 else ']$'
                    qa = parse_num(qlv, bij3); qb = parse_num(qrv, bij3)
                    qr = op1_func(qa, qb)
                    if qr is None: continue
                    # Q answer is 4 chars. May contain '>' = a free digit not in bij3.
                    free_digs3 = set(range(10)) - set(bij3.values())
                    # Try encoding with '>' = each free digit
                    for fd in free_digs3:
                        bij_inv_q = dict(bij_inv3); bij_inv_q[fd] = '>'
                        enc_q = encode(qr, bij_inv_q, 4)
                        if enc_q is None: continue
                        if rev_r1: enc_q = enc_q[::-1]
                        ans_count[(enc_q, op1_name)] = ans_count.get((enc_q, op1_name), 0) + 1
                        total += 1

print('Total Q solutions:', total)
print('Top by op:')
from collections import Counter
ops_counter = Counter()
for (a, o), c in ans_count.items():
    ops_counter[o] += c
print(ops_counter.most_common(10))
print('Top answers:')
by_ans = {}
for (a, o), c in ans_count.items():
    by_ans[a] = by_ans.get(a, 0) + c
for ans, cnt in sorted(by_ans.items(), key=lambda x: -x[1])[:20]:
    print(f'  {ans}: {cnt}')

# Show specific candidates including '>'
print('\nAnswers containing > :')
for (a, o), c in sorted(ans_count.items(), key=lambda x: -x[1])[:30]:
    if '>' in a: print(f'  {a} (op={o}): {c}')
