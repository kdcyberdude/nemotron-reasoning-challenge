"""Search for shared bijection where each operator uses possibly-different formula."""
from itertools import permutations
import json

p = json.loads(open('dataset/problems/b0206bb7.jsonl').read())
examples = p['examples']
q = p['question']

# Group by op
by_op = {}
for e in examples:
    iv, ov = e['input_value'], e['output_value']
    if len(iv) == 5:
        by_op.setdefault(iv[2], []).append((iv[0:2], iv[3:5], ov))

q_lv, q_op, q_rv = q[0:2], q[2], q[3:]

# All digit chars used in operands and outputs
chars = set()
for op, pairs in by_op.items():
    for lv, rv, ov in pairs:
        chars.update(lv + rv)
        body = ov[1:] if ov.startswith(op) else ov
        chars.update(body)
chars.update(q_lv + q_rv)
chars = sorted(chars)
print('chars:', chars, len(chars))

# Define operator candidate formulas (a, b => result)
formulas = [
    ('add', lambda a, b: a + b),
    ('sub', lambda a, b: a - b),
    ('mul', lambda a, b: a * b),
    ('b_minus_a', lambda a, b: b - a),
    ('abs_diff', lambda a, b: abs(a - b)),
    ('add_minus_1', lambda a, b: a + b - 1),
    ('mul_minus_1', lambda a, b: a * b - 1),
    ('sub_minus_1', lambda a, b: a - b - 1),
    ('add_plus_1', lambda a, b: a + b + 1),
    ('mul_plus_1', lambda a, b: a * b + 1),
    ('sub_plus_1', lambda a, b: a - b + 1),
    ('xor', lambda a, b: a ^ b),
    ('a_plus_2b', lambda a, b: a + 2 * b),
    ('2a_plus_b', lambda a, b: 2 * a + b),
    ('a_minus_2b', lambda a, b: a - 2 * b),
    ('2a_minus_b', lambda a, b: 2 * a - b),
    ('b_minus_2a', lambda a, b: b - 2 * a),
    ('2b_minus_a', lambda a, b: 2 * b - a),
    ('a_plus_b_div2', lambda a, b: (a + b) // 2),
    ('a_plus_b_div2_p1', lambda a, b: (a + b) // 2 + 1),
    ('sum_sq', lambda a, b: (a + b) ** 2),
    ('diff_sq', lambda a, b: (a - b) ** 2),
    ('mul_plus_sum', lambda a, b: a * b + a + b),
    ('mul_minus_sum', lambda a, b: a * b - a - b),
    ('mul_plus_a', lambda a, b: a * b + a),
    ('mul_plus_b', lambda a, b: a * b + b),
    ('mul_minus_a', lambda a, b: a * b - a),
    ('mul_minus_b', lambda a, b: a * b - b),
    ('a_sq_plus_b', lambda a, b: a * a + b),
    ('b_sq_plus_a', lambda a, b: b * b + a),
    ('a_sq_minus_b', lambda a, b: a * a - b),
    ('b_sq_minus_a', lambda a, b: b * b - a),
    ('a_sq_plus_b_sq', lambda a, b: a * a + b * b),
    ('a_sq_minus_b_sq', lambda a, b: a * a - b * b),
    ('3a', lambda a, b: 3 * a),
    ('3b', lambda a, b: 3 * b),
    ('triple_sum', lambda a, b: 3 * (a + b)),
    ('triple_diff', lambda a, b: 3 * (a - b)),
    # interleave variants for 4-char results
    ('interleave_ab', lambda a, b: (a // 10) * 1000 + (b // 10) * 100 + (a % 10) * 10 + (b % 10)),
    ('interleave_ba', lambda a, b: (b // 10) * 1000 + (a // 10) * 100 + (b % 10) * 10 + (a % 10)),
    ('rev_a_cat_b', lambda a, b: (a % 10) * 1000 + (a // 10) * 100 + (b // 10) * 10 + (b % 10)),
    ('a_cat_rev_b', lambda a, b: (a // 10) * 1000 + (a % 10) * 100 + (b % 10) * 10 + (b // 10)),
    ('concat_ab', lambda a, b: a * 100 + b),
    ('concat_ba', lambda a, b: b * 100 + a),
]

# transforms: (reverse_lv, reverse_rv, reverse_res)
transforms = [
    (False, False, False),
    (False, False, True),
    (True, False, False),
    (True, False, True),
    (False, True, False),
    (False, True, True),
    (True, True, False),
    (True, True, True),
]

def dec(s, m, rev=False):
    if rev:
        s = s[::-1]
    return sum(m[c] * (10**(len(s)-i-1)) for i, c in enumerate(s))

def encode_val(val, rlen, inv, rev_res=False):
    if val < 0 or val >= 10**rlen:
        return None
    s = str(val).zfill(rlen)
    if rev_res:
        s = s[::-1]
    try:
        return ''.join(inv[int(d)] for d in s)
    except KeyError:
        return None

# For each op, find which formulas can match given the bijection
# Strategy: try all permutations of 10 digits → 10 chars (10! = 3.6M)
# For each perm, check that EACH op has at least one (formula, transform) that fits all its examples.
# Then output configs.

print('Starting brute search...')
import time
t0 = time.time()
solutions = []  # (m, op_to_formula_transform)
count = 0
for perm in permutations(range(10)):
    count += 1
    m = dict(zip(chars, perm))
    inv = {v: k for k, v in m.items()}
    ok = True
    op_configs = {}
    for op, pairs in by_op.items():
        found_cfg = None
        for tr in transforms:
            rl, rr, rres = tr
            for fname, ffn in formulas:
                match = True
                for lv, rv, ov in pairs:
                    if ov.startswith(op):  # signed result
                        sign = -1
                        body = ov[1:]
                    elif ov.startswith('-') and op != '-':
                        sign = -1
                        body = ov[1:]
                    else:
                        sign = 1
                        body = ov
                    if any(c not in m for c in body):
                        match = False
                        break
                    a = dec(lv, m, rl)
                    b = dec(rv, m, rr)
                    try:
                        raw = ffn(a, b)
                    except Exception:
                        match = False
                        break
                    # Check if raw equals expected
                    expected = dec(body, m, rres) * sign
                    if raw != expected:
                        match = False
                        break
                if match:
                    found_cfg = (fname, tr)
                    break
            if found_cfg:
                break
        if not found_cfg:
            ok = False
            break
        op_configs[op] = found_cfg
    if ok:
        solutions.append((dict(m), op_configs))
        if len(solutions) >= 20:
            break
    if count % 500000 == 0:
        print(f'  Tried {count}, found {len(solutions)} solutions ({time.time()-t0:.1f}s)')

print(f'Done. Found {len(solutions)} solutions in {time.time()-t0:.1f}s')
for m, oc in solutions[:5]:
    print(' bij:', m)
    print(' op_cfg:', oc)
    # Compute answer
    lv = q_lv; rv = q_rv
    if any(c not in m for c in lv + rv):
        print('  missing chars in question')
    else:
        cfg = oc.get(q_op)
        if cfg:
            fname, (rl, rr, rres) = cfg
            ffn = dict(formulas)[fname]
            a = dec(lv, m, rl)
            b = dec(rv, m, rr)
            r = ffn(a, b)
            inv = {v: k for k, v in m.items()}
            for rlen in [2, 3, 4]:
                enc = encode_val(abs(r) if r < 0 else r, rlen, inv, rres)
                if enc is not None:
                    s = ('-' if r < 0 else '') + enc
                    print(f'  rlen={rlen}: answer={s}')
        else:
            print('  no cfg for q_op', q_op)
