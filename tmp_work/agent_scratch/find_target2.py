"""Approach 2: Maybe op chars are also in bijection.
Or: maybe the result is computed differently.

Let's also try allowing op chars as values in result encoding.

Or maybe: the result can also include op chars (':', '<', '`') as "tokens" not digits.

Actually let me reconsider: '>' is in answer but NOT in any example.
What if '>' is in bijection but happens to not be used in examples?
The original bij must accommodate '>' even though we only see it in answer.

The bijection must be n_chars <= 10. Maybe the bijection skips the op chars.
Let's count fresh:
- Examples + question + answer chars: $, &, (, /, ?, ], {, |, >  + op chars :,<,`
- 9 value chars + 3 op chars = 12 total
- If op chars are NOT in bij, then 9 value chars to 10 digits is feasible.

But what if op char is ALSO a value char? E.g., ':' = some digit.
Then ex1 input ||:]? = 5 chars all bij-mapped, output ]$?& = 4 chars.
Different problem entirely.

Let me try: assume ops are NOT in bij. 9 chars including '>'. Bij maps 9 chars to 9 of 10 digits.
But I've tried that. Let me try: maybe '>' is one of the existing chars' aliases or there's a parsing issue.

Or maybe there's a TYPO in the answer? Let me see if there's a 4-char answer that would
make ex1's bij+op consistent for Q.

With bij {'$':1, '&':2, '?':3, ']':0, '|':4, '(':8, '{':5, '/':7}:
$] = 10, ]$ = 1
Possible Q answers via mul (which is forced for ex1):
10 * 1 = 10 -> 0010 = ']]?$'

What gives '](>?' = 0,8,X,3?
Let me try if op is different than ex1.

Wait - one option I didn't fully test: the ENCODING of the result. Maybe result digits get
PREFIXED with the op char or something. Or maybe the answer has explicit op char.

Actually look: answer '](>?' has 4 chars. None of them are ':' '<' or '`'. So no op in result.

Let me try: maybe the result is encoded with LEADING ZEROS as a different char (not bij_inv[0])
Or maybe '>' is a "negative sign" or special marker?

Actually, looking at the brute_fast finding "$]" with 8 votes - the brute is voting for 2-char answer.
What if the answer should be 2 chars but somehow the answer is 4?

Maybe the answer is wrong in the dataset! But I should respect it.

Let me try: do the examples maybe use answer length = output for some pattern (not consistent)?
- ex1: 5 chars in, 4 chars out (4 = len(LV)+len(RV))
- ex2: 5 chars in, 2 chars out (2 = min len)
- ex3: 5 chars in, 3 chars out (3 = ?)
- Q: 5 chars in, 4 chars out

What determines output length?
ex1 mul: 44*3 = 132, natural len = 3. Output = 4 (padded). So out_len = max(input digits) or something.
Actually maybe out_len = len(LV) + len(RV) for some ops:
- ex1: 4 = 2+2 (mul max length)
- ex2: 2 = ?  For (43+54)//2 = 48, length 2. 2 = average len?
- ex3: 3 = ?  det = 5, length 1, padded to 3?

Actually maybe the output length = number of digits of result OR some other rule. The result
has natural length and is encoded as-is (with leading-zero pad maybe).

Approach: brute over EVERY possible bij with '>' included in mapping, and look for ANY combination
of ops/transforms that produces answer = '](>?'.
"""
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

# Expand op set with more candidates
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
    'mul_2a_b': safe_int(lambda a,b: 2*a*b),
    'mul_a_2b': safe_int(lambda a,b: a*2*b),
    'mul_a_plus_1': safe_int(lambda a,b: a*(b+1)),
    'mul_b_plus_1': safe_int(lambda a,b: (a+1)*b),
    'mul_plus1': safe_int(lambda a,b: a*b+1),
    'mul_plus10': safe_int(lambda a,b: a*b+10),
    'mul_minus10': safe_int(lambda a,b: a*b-10),
    'sub_dig_sum_ab': safe_int(lambda a,b: a*b - ((a//10)+(a%10)+(b//10)+(b%10))),
    'add_dig_sum_ab': safe_int(lambda a,b: a*b + ((a//10)+(a%10)+(b//10)+(b%10))),
    'a_plus_b_concat': safe_int(lambda a,b: a*100 + (a+b)),
    'a_times_b_plus_a': safe_int(lambda a,b: a*b + a),
    'a_times_b_plus_b': safe_int(lambda a,b: a*b + b),
    'a_times_b_minus_a': safe_int(lambda a,b: a*b - a),
    'a_times_b_minus_b': safe_int(lambda a,b: a*b - b),
    'a_plus_b_squared': safe_int(lambda a,b: (a+b)**2 // 4),  # weird
    'b_squared_minus_a': safe_int(lambda a,b: b*b - a),
    'a_squared_minus_b': safe_int(lambda a,b: a*a - b),
    'a_plus_b_times_a_minus_b': safe_int(lambda a,b: (a+b)*(a-b)),
}
TRANSFORMS = [(rl, rr, rrr) for rl in [False, True] for rr in [False, True] for rrr in [False, True]]

# All 9 chars with bij to digits.
# Approach: iterate over bij for 9 chars (with constraint: '>' = some digit not in {0..9} \ used)
# 10!/1! = 3.6M perms times 50 ops * 8 transforms = way too many.
# Better: iterate over bij_inv (10 digit -> char mapping where one digit may not appear, or all 9 chars used)
# Equivalently: pick 9 digits out of 10 in some order = 10!/1! = 3.6M.

# Faster: fix ex1's (op, transform), iterate ex1 bij (5 chars, 5K perms), compute possible
# results for Q given those constraints, check against target.

all_chars = ['$', '&', '(', '/', '?', ']', '{', '|', '>']  # 9 chars
ex1_chars = ['|', ']', '?', '$', '&']
ex2_chars_new = ['(', '{']
ex3_chars_new = ['/']
q_chars_new = ['>']  # only in Q answer

q_ans_target = '](>?'

found = []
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
            # ex1 OK. Q answer needs to be '](>?' = bij_inv[] + bij_inv[(] + bij_inv[>] + bij_inv[?]
            # We know ] = bij[']'], ? = bij['?'] from ex1
            # We need to find bij[(] and bij[>]
            # The Q result must encode to '](>?' which means digits are:
            # bij[]] bij[(] bij[>] bij[?]
            free_digs = list(set(range(10)) - set(d_ex1))
            for d_paren in free_digs:
                for d_gt in free_digs:
                    if d_paren == d_gt: continue
                    # Q result = 1000*bij[]] + 100*d_paren + 10*d_gt + bij[?]
                    target_qr = 1000*bij[']'] + 100*d_paren + 10*d_gt + bij['?']
                    # Reverse if rev_r
                    if rev_r:
                        # actual encoded reversed back: target_qr digit-reversed (4 digits)
                        s_t = str(target_qr).zfill(4)
                        target_qr = int(s_t[::-1])
                    # Compute Q applying op with current transforms
                    qlv = '$]'[::-1] if rev_lv else '$]'
                    qrv = ']$'[::-1] if rev_rv else ']$'
                    qa = parse_num(qlv, bij); qb = parse_num(qrv, bij)
                    qr_actual = op_func(qa, qb)
                    if qr_actual is None: continue
                    if qr_actual != target_qr: continue
                    # OK now we need to add the '(' and '>' to bij, and check ex2 and ex3
                    bij_full = dict(bij)
                    bij_full['('] = d_paren
                    bij_full['>'] = d_gt
                    bij_inv_full = {v: k for k, v in bij_full.items()}
                    # Check ex2: requires { and uses (
                    free_for_ex2 = set(range(10)) - set(bij_full.values())
                    for d_brace in free_for_ex2:
                        bij_e2 = dict(bij_full); bij_e2['{'] = d_brace
                        bij_inv_e2 = {v: k for k, v in bij_e2.items()}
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
                                    ex2_ok = True; ex2_choice = (op2_name, t2); break
                            if ex2_ok: break
                        if not ex2_ok: continue
                        # ex3
                        free_for_ex3 = set(range(10)) - set(bij_e2.values())
                        for d_slash in free_for_ex3:
                            bij_e3 = dict(bij_e2); bij_e3['/'] = d_slash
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
                                        ex3_ok = True; ex3_choice = (op3_name, t3); break
                                if ex3_ok: break
                            if not ex3_ok: continue
                            found.append((op_name, transforms, bij_e3, ex2_choice, ex3_choice))
                            if len(found) <= 30:
                                print(f'OP1={op_name} T={transforms} bij={dict(sorted(bij_e3.items()))} ex2={ex2_choice} ex3={ex3_choice}')

print(f'\nTotal: {len(found)}')
