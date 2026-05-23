"""Find any combination that gives Q answer = '](>?' """
import json
import math
from itertools import permutations

p = json.loads(open('/home/kd/Desktop/proj/kaggle/nemotron/dataset/problems/5e95a417.jsonl').read())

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

# Q: $] : ]$ -> ](>?  (target = '](>?')
# We know:
# ex1: || : ]? -> ]$?&  (same op as Q)
# Q's chars: $, ], (, >, ?  (5 distinct, all need bij entries)
# So '(' is in answer too, plus '>'

# But '(' appears in ex2/ex3 with mapping. Let me see what mappings the target answer implies.
# answer = '](>?', the digits are bij(]) bij(() bij(>) bij(?)
# This 4-digit number = R = result of Q's op on $] and ]$.

ex_data = [
    ('||', ':', ']?', ']$?&'),
    ('|?', '<', '{|', '(|'),
    ('?(', '`', '&/', ']]{'),
]
q_lv, q_op, q_rv, q_target = '$]', ':', ']$', '](>?'

# All chars in bij: $, ], ?, |, &, (, {, /, >  = 9 chars
all_chars = sorted(set('$]?|&({/>'))
print('All chars:', all_chars, len(all_chars))

# For each bijection of 9 chars to 9 of 10 digits (10!/1! = 3.6M perms)
# this is too many. Let's prune: for each (op1, transform1) for ex1, find bij that satisfies ex1.
# Then for those, verify Q matches '](>?'.
# Then verify ex2 and ex3.

target_answers = []

q_ans_target = '](>?'

# Search: for each (op_for_':', transform_for_':'), iterate ex1's bij (chars |,],?,$,&)
# AND iterate bij[(], bij[>] (chars appearing in answer)
# Then check Q result matches, then verify ex2, ex3
ex1_chars = ['|', ']', '?', '$', '&']
q_new_chars = ['(', '>']  # appear in Q answer
ex2_chars_new = ['{']  # ( is already added via Q_new_chars
ex3_chars_new = ['/']

found = []

# Iterate ops for ex1 (= Q op):
for op_name, op_func in OPS.items():
    for transforms in TRANSFORMS:
        rev_lv, rev_rv, rev_r = transforms
        for d_ex1 in permutations(range(10), len(ex1_chars)):
            bij = dict(zip(ex1_chars, d_ex1))
            bij_inv = {v: k for k, v in bij.items()}
            # Check ex1
            lv = '||'[::-1] if rev_lv else '||'
            rv = ']?'[::-1] if rev_rv else ']?'
            a = parse_num(lv, bij); b = parse_num(rv, bij)
            r = op_func(a, b)
            if r is None: continue
            enc = encode(r, bij_inv, len(']$?&'))
            if enc is None: continue
            if rev_r: enc = enc[::-1]
            if enc != ']$?&': continue
            # ex1 OK. Now apply Q with same op,transform.
            # Q chars include ( and > which aren't in bij yet.
            free_digs = set(range(10)) - set(d_ex1)
            for d_qnew in permutations(free_digs, 2):
                bij_q = dict(bij)
                bij_q['('] = d_qnew[0]; bij_q['>'] = d_qnew[1]
                bij_inv_q = {v: k for k, v in bij_q.items()}
                qlv = '$]'[::-1] if rev_lv else '$]'
                qrv = ']$'[::-1] if rev_rv else ']$'
                qa = parse_num(qlv, bij_q); qb = parse_num(qrv, bij_q)
                qr = op_func(qa, qb)
                if qr is None: continue
                enc_q = encode(qr, bij_inv_q, 4)
                if enc_q is None: continue
                if rev_r: enc_q = enc_q[::-1]
                if enc_q != q_ans_target: continue
                # Q matches! Now verify ex2 and ex3
                # ex2 chars: {, plus ( in input - but ( in bij_q already
                free_for_ex2 = set(range(10)) - set(bij_q.values())
                for d_ex2 in free_for_ex2:
                    bij_e2 = dict(bij_q)
                    bij_e2['{'] = d_ex2
                    bij_inv_e2 = {v: k for k, v in bij_e2.items()}
                    # Check ex2 with any op,transform
                    ex2_ok = False
                    for op2_name, op2_func in OPS.items():
                        for t2 in TRANSFORMS:
                            rl2, rr2, rrr2 = t2
                            lv2 = '|?'[::-1] if rl2 else '|?'
                            rv2 = '{|'[::-1] if rr2 else '{|'
                            a2 = parse_num(lv2, bij_e2); b2 = parse_num(rv2, bij_e2)
                            r2 = op2_func(a2, b2)
                            if r2 is None: continue
                            enc2 = encode(r2, bij_inv_e2, len('(|'))
                            if enc2 is None: continue
                            if rrr2: enc2 = enc2[::-1]
                            if enc2 == '(|':
                                ex2_ok = True
                                ex2_op = op2_name; break
                        if ex2_ok: break
                    if not ex2_ok: continue
                    # ex3
                    free_for_ex3 = set(range(10)) - set(bij_e2.values())
                    for d_ex3 in free_for_ex3:
                        bij_e3 = dict(bij_e2)
                        bij_e3['/'] = d_ex3
                        bij_inv_e3 = {v: k for k, v in bij_e3.items()}
                        ex3_ok = False
                        for op3_name, op3_func in OPS.items():
                            for t3 in TRANSFORMS:
                                rl3, rr3, rrr3 = t3
                                lv3 = '?('[::-1] if rl3 else '?('
                                rv3 = '&/'[::-1] if rr3 else '&/'
                                a3 = parse_num(lv3, bij_e3); b3 = parse_num(rv3, bij_e3)
                                r3 = op3_func(a3, b3)
                                if r3 is None: continue
                                enc3 = encode(r3, bij_inv_e3, len(']]{'))
                                if enc3 is None: continue
                                if rrr3: enc3 = enc3[::-1]
                                if enc3 == ']]{':
                                    ex3_ok = True
                                    ex3_op = op3_name; break
                            if ex3_ok: break
                        if not ex3_ok: continue
                        found.append((op_name, transforms, bij_e3, ex2_op, ex3_op))
                        if len(found) <= 20:
                            print(f'OP1={op_name} T={transforms} bij={dict(sorted(bij_e3.items()))} ex2={ex2_op} ex3={ex3_op}')

print(f'\nFound {len(found)} solutions producing Q = "](>?"')
