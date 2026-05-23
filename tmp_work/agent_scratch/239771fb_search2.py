#!/usr/bin/env python3
"""Search with proper TRANSFORMS and op_cfg per op."""
import itertools
import numpy as np
import time

EXAMPLES = [
    ('$)', '}', '/)', '$}'),
    ('">', '?', "#'", '|/>'),
    ('#|', '}', '$>', '))}'),
    ("'|", '?', '#$', '${'),
    ('$#', '\\', '#>', '$#)>'),
]

# Digit chars: appear in lhs, rhs, or output body
DIGIT_CHARS = sorted(['"', '#', '$', "'", ')', '/', '>', '{', '|', '}'])
print('DIGIT_CHARS:', DIGIT_CHARS, len(DIGIT_CHARS))

# Transforms (rl, rr, rres) — reverse lhs, reverse rhs, reverse result
TRANSFORMS = [
    (False, False, False),
    (False, False, True),
    (True,  False, False),
    (True,  False, True),
    (False, True,  False),
    (False, True,  True),
    (True,  True,  False),
    (True,  True,  True),
]

# Ops
def safe_div(a, b): return a // b if b != 0 else -1
def safe_mod(a, b): return a % b if b != 0 else -1
def safe_b_mod(a, b): return b % a if a != 0 else -1
def safe_b_div(a, b): return b // a if a != 0 else -1

OPS_SCALAR = {
    'add': lambda a, b: a + b,
    'sub': lambda a, b: a - b,
    'mul': lambda a, b: a * b,
    'abs_diff': lambda a, b: abs(a - b),
    'b-a': lambda a, b: b - a,
    'xor': lambda a, b: a ^ b,
    'or':  lambda a, b: a | b,
    'and': lambda a, b: a & b,
    'concat_ab': lambda a, b: a * 100 + b,
    'concat_ba': lambda a, b: b * 100 + a,
    'dbl_sum': lambda a, b: 2*(a+b),
    'pow2_a': lambda a, b: a*a,
    'pow2_b': lambda a, b: b*b,
    '(a+b)^2': lambda a, b: (a+b)**2,
    '(a-b)^2': lambda a, b: (a-b)**2,
    'a^2+b^2': lambda a, b: a*a + b*b,
    'a^2-b^2': lambda a, b: a*a - b*b,
    'a^2+b': lambda a, b: a*a + b,
    'b^2+a': lambda a, b: b*b + a,
    'a^2-b': lambda a, b: a*a - b,
    'b^2-a': lambda a, b: b*b - a,
    'a*b+1': lambda a, b: a*b + 1,
    'a*b-1': lambda a, b: a*b - 1,
    'a*b+a': lambda a, b: a*b + a,
    'a*b-a': lambda a, b: a*b - a,
    'a*b+b': lambda a, b: a*b + b,
    'a*b-b': lambda a, b: a*b - b,
    'a+b+1': lambda a, b: a+b+1,
    'a+b-1': lambda a, b: a+b-1,
    'a-b+1': lambda a, b: a-b+1,
    'a-b-1': lambda a, b: a-b-1,
    'b-a+1': lambda a, b: b-a+1,
    'b-a-1': lambda a, b: b-a-1,
    '2a+b': lambda a, b: 2*a+b,
    'a+2b': lambda a, b: a+2*b,
    '2a-b': lambda a, b: 2*a-b,
    '2b-a': lambda a, b: 2*b-a,
    'max': max,
    'min': min,
    '3a': lambda a, b: 3*a,
    '3b': lambda a, b: 3*b,
    'cross_mul': lambda a, b: (a//10)*(b//10)+(a%10)*(b%10),
    'cross_mul_r': lambda a, b: (a//10)*(b%10)+(a%10)*(b//10),
    'det': lambda a, b: (a//10)*(b%10)-(a%10)*(b//10),
    'abs_det': lambda a, b: abs((a//10)*(b%10)-(a%10)*(b//10)),
    'dig_xor': lambda a, b: ((a//10)^(b//10))*10 + ((a%10)^(b%10)),
    'dig_or':  lambda a, b: ((a//10)|(b//10))*10 + ((a%10)|(b%10)),
    'dig_and': lambda a, b: ((a//10)&(b//10))*10 + ((a%10)&(b%10)),
    'dig_add_m10': lambda a, b: ((a//10+b//10)%10)*10 + ((a%10+b%10)%10),
    'dig_sub_m10': lambda a, b: ((a//10-b//10)%10)*10 + ((a%10-b%10)%10),
    'dig_abs_diff': lambda a, b: abs(a//10-b//10)*10 + abs(a%10-b%10),
    'dig_sum_sum': lambda a, b: (a//10+a%10) + (b//10+b%10),
    'dig_sum_diff': lambda a, b: (a//10+a%10) - (b//10+b%10),
    'dig_prod_sum': lambda a, b: (a//10)*(a%10) + (b//10)*(b%10),
    'dig_prod_diff': lambda a, b: (a//10)*(a%10) - (b//10)*(b%10),
    'rev_sum': lambda a, b: int(str(a+b)[::-1]) if a+b >= 0 else -1,
    'mod': safe_mod,
    'floordiv': safe_div,
    'b_mod_a': safe_b_mod,
    'b_floordiv_a': safe_b_div,
    'avg_floor': lambda a, b: (a+b)//2,
    'mul_plus_sum': lambda a, b: a*b + a + b,
    'mul_minus_sum': lambda a, b: a*b - a - b,
    'rev_a_cat_b': lambda a, b: int(str(a)[::-1] + str(b)) if a >= 0 and b >= 0 else -1,
    'a_cat_rev_b': lambda a, b: int(str(a) + str(b)[::-1]) if a >= 0 and b >= 0 else -1,
    'a_cat_a': lambda a, b: int(str(a) + str(a)) if a >= 0 else -1,
    'b_cat_b': lambda a, b: int(str(b) + str(b)) if b >= 0 else -1,
    'sum_cat_diff': lambda a, b: int(str(a+b) + str(abs(a-b))) if a >= 0 and b >= 0 else -1,
}

# Convert to numpy-vectorized
def to_np(fn):
    def wrapped(a, b):
        try:
            res = fn(a, b)
            if isinstance(res, (int, np.integer)):
                return np.full(len(a), res, dtype=np.int64)
            return np.asarray(res, dtype=np.int64)
        except Exception:
            return None
    return wrapped

# For numpy use, do specific arrays
def OP(name):
    return OPS_SCALAR[name]

# Build numpy ops for arrays
def OP_NP():
    np_ops = {}
    for name, fn in OPS_SCALAR.items():
        if name in ['mod', 'floordiv', 'b_mod_a', 'b_floordiv_a']:
            if name == 'mod':
                np_ops[name] = lambda a, b: np.where(b != 0, a % np.where(b != 0, b, 1), -1)
            elif name == 'floordiv':
                np_ops[name] = lambda a, b: np.where(b != 0, a // np.where(b != 0, b, 1), -1)
            elif name == 'b_mod_a':
                np_ops[name] = lambda a, b: np.where(a != 0, b % np.where(a != 0, a, 1), -1)
            elif name == 'b_floordiv_a':
                np_ops[name] = lambda a, b: np.where(a != 0, b // np.where(a != 0, a, 1), -1)
        elif name == 'rev_sum':
            def make_rev_sum():
                def f(a, b):
                    s = a + b
                    return np.where(s >= 100,
                                    (s%10)*100 + ((s//10)%10)*10 + s//100,
                                    np.where(s >= 10, (s%10)*10 + s//10,
                                             np.where(s >= 0, s, -1)))
                return f
            np_ops[name] = make_rev_sum()
        elif name == 'rev_a_cat_b':
            np_ops[name] = lambda a, b: (a%10)*1000 + (a//10)*100 + (b//10)*10 + (b%10)
        elif name == 'a_cat_rev_b':
            np_ops[name] = lambda a, b: (a//10)*1000 + (a%10)*100 + (b%10)*10 + (b//10)
        elif name == 'a_cat_a':
            np_ops[name] = lambda a, b: a*100 + a
        elif name == 'b_cat_b':
            np_ops[name] = lambda a, b: b*100 + b
        elif name == 'sum_cat_diff':
            def make_scd():
                def f(a, b):
                    s = a + b
                    d = np.abs(a - b)
                    # Need to count digits of d
                    # If d < 10: s*10 + d; elif d < 100: s*100 + d; etc
                    return np.where(d < 10, s*10 + d,
                                    np.where(d < 100, s*100 + d, s*1000 + d))
                return f
            np_ops[name] = make_scd()
        elif name == 'max':
            np_ops[name] = lambda a, b: np.maximum(a, b)
        elif name == 'min':
            np_ops[name] = lambda a, b: np.minimum(a, b)
        elif name == 'and':
            np_ops[name] = lambda a, b: a & b
        elif name == 'or':
            np_ops[name] = lambda a, b: a | b
        elif name == 'xor':
            np_ops[name] = lambda a, b: a ^ b
        elif name == 'abs_diff':
            np_ops[name] = lambda a, b: np.abs(a - b)
        elif name == 'abs_det':
            np_ops[name] = lambda a, b: np.abs((a//10)*(b%10)-(a%10)*(b//10))
        elif name == 'dig_abs_diff':
            np_ops[name] = lambda a, b: np.abs(a//10-b//10)*10 + np.abs(a%10-b%10)
        else:
            np_ops[name] = fn
    return np_ops

NP_OPS = OP_NP()
print(f'Num ops: {len(NP_OPS)}')

# Build all bijections
PERMS = np.array(list(itertools.permutations(range(10), 10)), dtype=np.int8)
print(f'Bijections: {len(PERMS)}')

c2i = {c: i for i, c in enumerate(DIGIT_CHARS)}

def get_digits(s, perms):
    return perms[:, [c2i[c] for c in s]]

def num_from_digits(d):
    n = np.zeros(len(d), dtype=np.int64)
    for i in range(d.shape[1]):
        n = n*10 + d[:, i].astype(np.int64)
    return n

# For each (rl, rr, rres) transform, compute decoded lv, rv, expected for each example
# rres reverses result string

# For each op symbol, find candidate (op_name, rl, rr, rres) that explains all examples
# with that op symbol

op_examples = {'}': [], '?': [], '\\': []}
for i, (l, op, r, out) in enumerate(EXAMPLES):
    op_examples[op].append(i)

# Precompute for each transform + each example: lv_num, rv_num, expected_val, rlen
print('Building transform tables...')
ex_under_transform = {}  # (ei, rl, rr, rres) -> (lv_num, rv_num, expected_val, rlen, max_val)
for ei, (l, op, r, out) in enumerate(EXAMPLES):
    for rl, rr, rres in TRANSFORMS:
        # Decode lhs, rhs (2 chars each)
        lv_d = get_digits(l, PERMS)  # (N, 2)
        if rl: lv_d = lv_d[:, ::-1]
        lv_num = lv_d[:, 0].astype(np.int64)*10 + lv_d[:, 1].astype(np.int64)
        rv_d = get_digits(r, PERMS)
        if rr: rv_d = rv_d[:, ::-1]
        rv_num = rv_d[:, 0].astype(np.int64)*10 + rv_d[:, 1].astype(np.int64)
        # Result body (no sign here - sign_chars is empty for our problem)
        out_body = out
        out_d = get_digits(out_body, PERMS)
        if rres: out_d = out_d[:, ::-1]
        rlen = len(out_body)
        powers = np.array([10**(rlen-1-i) for i in range(rlen)], dtype=np.int64)
        expected_val = (out_d.astype(np.int64) * powers).sum(axis=1)
        max_val = 10**rlen - 1
        ex_under_transform[(ei, rl, rr, rres)] = (lv_num, rv_num, expected_val, rlen, max_val)
print('Done.')

# For each op_symbol, find candidate (op_name, rl, rr, rres) that work for ALL examples with that op_symbol
# Find bijection mask too.

t0 = time.time()

candidates_by_op = {}  # op_sym -> list of (op_name, rl, rr, rres, mask)

for op_sym, ei_list in op_examples.items():
    if not ei_list:
        continue
    cands = []
    for op_name, op_fn in NP_OPS.items():
        for rl, rr, rres in TRANSFORMS:
            mask = np.ones(len(PERMS), dtype=bool)
            for ei in ei_list:
                lv_num, rv_num, exp_val, rlen, max_val = ex_under_transform[(ei, rl, rr, rres)]
                try:
                    with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
                        r = op_fn(lv_num, rv_num)
                    if isinstance(r, (int, np.integer)):
                        r = np.full(len(PERMS), int(r), dtype=np.int64)
                    r = np.asarray(r, dtype=np.int64)
                except Exception:
                    mask = np.zeros(len(PERMS), dtype=bool)
                    break
                valid = (r >= 0) & (r <= max_val) & (r == exp_val)
                mask &= valid
                if not mask.any():
                    break
            if mask.any():
                cands.append((op_name, rl, rr, rres, mask))
    candidates_by_op[op_sym] = cands
    print(f'op {op_sym!r}: {len(cands)} cand op-configs')

print(f'Phase 1: {time.time()-t0:.2f}s')

# Now intersect across ops
print('Phase 2: combining...')
solutions = []
for op1_name, rl1, rr1, rres1, m1 in candidates_by_op['}']:
    for op2_name, rl2, rr2, rres2, m2 in candidates_by_op['?']:
        m12 = m1 & m2
        if not m12.any():
            continue
        for op3_name, rl3, rr3, rres3, m3 in candidates_by_op['\\']:
            m_all = m12 & m3
            if m_all.any():
                idxs = np.where(m_all)[0]
                for idx in idxs[:3]:
                    bij_arr = PERMS[idx]
                    bij = {DIGIT_CHARS[i]: int(bij_arr[i]) for i in range(10)}
                    solutions.append({
                        '}': (op1_name, rl1, rr1, rres1),
                        '?': (op2_name, rl2, rr2, rres2),
                        '\\': (op3_name, rl3, rr3, rres3),
                        'bij': bij,
                    })

print(f'Total: {len(solutions)} solutions in {time.time()-t0:.2f}s')

# Predict question for each
def encode(v, rlen, inv, rres):
    if v is None or v < 0:
        return None
    s = str(v).zfill(rlen)
    if len(s) > rlen:
        return None
    if rres: s = s[::-1]
    try:
        return ''.join(inv[int(d)] for d in s)
    except (KeyError, ValueError):
        return None

q_l, q_op, q_r = '"\'', '}', '|"'
GOLD = '|)}'

print('\nQ predictions (op_}, op_?, op_\\) [bij]:')
seen = set()
for s in solutions:
    op_name, rl, rr, rres = s[q_op]
    bij = s['bij']
    inv = {v: k for k, v in bij.items()}
    lv = bij[q_l[0]]*10 + bij[q_l[1]]
    rv = bij[q_r[0]]*10 + bij[q_r[1]]
    if rl: lv = (lv % 10)*10 + lv // 10
    if rr: rv = (rv % 10)*10 + rv // 10
    op_fn = OPS_SCALAR[op_name]
    try:
        raw = op_fn(lv, rv)
    except Exception:
        raw = None
    # Try lengths 2, 3, 4
    encs = []
    for L in [3, 2, 4]:
        e = encode(raw, L, inv, rres)
        if e:
            encs.append((L, e))
    key = (s['}'], s['?'], s['\\'], tuple(sorted(bij.items())))
    if key in seen: continue
    seen.add(key)
    print(f"  }}={s['}']}, ?={s['?']}, \\={s['\\']}")
    print(f"  raw={raw} encs={encs}")
    print(f"  bij={bij}")
    if any(e == GOLD for _, e in encs):
        print("  *** MATCHES GOLD ***")
