"""Cross-check: find bij,(op_per_example, transform_per_example) that satisfies all 3 examples
and gives a unique question answer."""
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

known_chars = sorted(set('$&(/?]{|'))  # 8 known chars
print('Known chars:', known_chars)

# For each bij over 8 chars to 10 digits (1.8M perms), check if all 3 examples valid for SOME op_per_ex
# Track answers for the question.

ex_data = []
for e in ex:
    iv, ov = e['input_value'], e['output_value']
    ex_data.append((iv[0:2], iv[2], iv[3:5], ov))
q_lv, q_op, q_rv = p['question'][0:2], p['question'][2], p['question'][3:5]
q_out_len = len(p['answer'])
print('Q layout:', q_lv, q_op, q_rv, 'out_len:', q_out_len)

# Check op for the question equals one of the example ops:
# Examples have ops ':', '<', '`'. Q has ':'. So Q uses same op as ex1.
# Find op_for_':' such that ex1 satisfies => that gives Q's answer

ans_count = {}
solutions_count = 0

for digits in permutations(range(10), len(known_chars)):
    bij = dict(zip(known_chars, digits))
    bij_inv = {v: k for k, v in bij.items()}
    # For each example, find compatible (op, transform). For Q, op is ':' same as ex1.
    # We require: ex2, ex3 valid; ex1's (op, transform) determines what to do for Q.

    # Find all (op, transform) for ex1
    ex1_lv, ex1_op_c, ex1_rv, ex1_out = ex_data[0]
    ex2_lv, ex2_op_c, ex2_rv, ex2_out = ex_data[1]
    ex3_lv, ex3_op_c, ex3_rv, ex3_out = ex_data[2]

    # Compute ex2 valid combos
    ex2_ok = False
    for op_name, op_func in OPS.items():
        for transforms in TRANSFORMS:
            rev_lv, rev_rv, rev_r = transforms
            lv = ex2_lv[::-1] if rev_lv else ex2_lv
            rv = ex2_rv[::-1] if rev_rv else ex2_rv
            a = parse_num(lv, bij); b = parse_num(rv, bij)
            r = op_func(a, b)
            if r is None: continue
            enc = encode(r, bij_inv, len(ex2_out))
            if enc is None: continue
            if rev_r: enc = enc[::-1]
            if enc == ex2_out:
                ex2_ok = True
                break
        if ex2_ok: break
    if not ex2_ok: continue

    ex3_ok = False
    for op_name, op_func in OPS.items():
        for transforms in TRANSFORMS:
            rev_lv, rev_rv, rev_r = transforms
            lv = ex3_lv[::-1] if rev_lv else ex3_lv
            rv = ex3_rv[::-1] if rev_rv else ex3_rv
            a = parse_num(lv, bij); b = parse_num(rv, bij)
            r = op_func(a, b)
            if r is None: continue
            enc = encode(r, bij_inv, len(ex3_out))
            if enc is None: continue
            if rev_r: enc = enc[::-1]
            if enc == ex3_out:
                ex3_ok = True
                break
        if ex3_ok: break
    if not ex3_ok: continue

    # Now find ex1's (op, transform), apply same to Q
    for op_name, op_func in OPS.items():
        for transforms in TRANSFORMS:
            rev_lv, rev_rv, rev_r = transforms
            lv = ex1_lv[::-1] if rev_lv else ex1_lv
            rv = ex1_rv[::-1] if rev_rv else ex1_rv
            a = parse_num(lv, bij); b = parse_num(rv, bij)
            r = op_func(a, b)
            if r is None: continue
            enc = encode(r, bij_inv, len(ex1_out))
            if enc is None: continue
            if rev_r: enc = enc[::-1]
            if enc == ex1_out:
                # Apply to Q
                qlv = q_lv[::-1] if rev_lv else q_lv
                qrv = q_rv[::-1] if rev_rv else q_rv
                qa = parse_num(qlv, bij); qb = parse_num(qrv, bij)
                qr = op_func(qa, qb)
                if qr is None: continue
                # For Q, the answer length is q_out_len = 4 (but we don't know that yet)
                # Need to allow '>' to be a new char (9th char) mapped to unused digit
                # We have 8 chars used. 2 free digits.
                used_digits = set(bij.values())
                free_digits = set(range(10)) - used_digits
                # Try each target length to be the natural length OR padded
                for tlen in [q_out_len, len(str(qr)) if qr >= 0 else 1]:
                    enc_q = encode(qr, bij_inv, tlen)
                    if enc_q is not None:
                        # Now '>' might appear if a digit in result is not in bij_inv (i.e., unused digit)
                        if rev_r: enc_q = enc_q[::-1]
                        # Tally
                        ans_count[enc_q] = ans_count.get(enc_q, 0) + 1
                        solutions_count += 1
                        if solutions_count <= 5:
                            print(f'bij={bij}, op={op_name}, t={transforms}, q={qa} op {qb} = {qr} -> {enc_q}')

                # Also try: Q has '>' as one digit -> encode produces None because of missing digit
                # We add '>' to bij_inv as a temporary mapping for free digit
                for fd in free_digits:
                    bij_inv2 = dict(bij_inv)
                    bij_inv2[fd] = '>'
                    enc_q = encode(qr, bij_inv2, q_out_len)
                    if enc_q is not None:
                        if rev_r: enc_q = enc_q[::-1]
                        # Only count if it has '>' in it (otherwise duplicate)
                        if '>' in enc_q:
                            ans_count[enc_q] = ans_count.get(enc_q, 0) + 1
                            solutions_count += 1

print('Total solutions:', solutions_count)
print('Top answers:')
for ans, cnt in sorted(ans_count.items(), key=lambda x: -x[1])[:20]:
    print(f'  {ans}: {cnt}')
