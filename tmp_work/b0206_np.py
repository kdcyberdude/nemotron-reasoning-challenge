"""Fast numpy brute search for shared bijection."""
import numpy as np
import json
from itertools import permutations
import time

p = json.loads(open('dataset/problems/b0206bb7.jsonl').read())
examples = p['examples']
q = p['question']

by_op = {}
for e in examples:
    iv, ov = e['input_value'], e['output_value']
    if len(iv) == 5:
        by_op.setdefault(iv[2], []).append((iv[0:2], iv[3:5], ov))

q_lv, q_op, q_rv = q[0:2], q[2], q[3:]

# All digit chars
chars = set()
for op, pairs in by_op.items():
    for lv, rv, ov in pairs:
        chars.update(lv + rv)
        body = ov[1:] if ov.startswith(op) else (ov[1:] if ov.startswith('-') else ov)
        chars.update(body)
chars.update(q_lv + q_rv)
chars = sorted(chars)
print('chars:', chars, len(chars))
k = len(chars)
ci = {c: i for i, c in enumerate(chars)}

# Generate all P(10, k) permutations as numpy array
print(f'Generating {k}-perms...')
import math
N_perms = math.perm(10, k)
print(f'N = {N_perms}')

# Build perms (slow but cached approach)
perms = np.array(list(permutations(range(10), k)), dtype=np.int32)
print('perms shape:', perms.shape)

# Formulas (numpy)
formulas = {
    'add':         lambda a, b: a + b,
    'sub':         lambda a, b: a - b,
    'mul':         lambda a, b: a * b,
    'b_minus_a':   lambda a, b: b - a,
    'add_p1':      lambda a, b: a + b + 1,
    'add_m1':      lambda a, b: a + b - 1,
    'mul_p1':      lambda a, b: a * b + 1,
    'mul_m1':      lambda a, b: a * b - 1,
    'sub_p1':      lambda a, b: a - b + 1,
    'sub_m1':      lambda a, b: a - b - 1,
    'b_min_a_p1':  lambda a, b: b - a + 1,
    'b_min_a_m1':  lambda a, b: b - a - 1,
    'xor':         lambda a, b: a ^ b,
    '2a_plus_b':   lambda a, b: 2 * a + b,
    'a_plus_2b':   lambda a, b: a + 2 * b,
    '2a_minus_b':  lambda a, b: 2 * a - b,
    'a_minus_2b':  lambda a, b: a - 2 * b,
    '2b_minus_a':  lambda a, b: 2 * b - a,
    'b_minus_2a':  lambda a, b: b - 2 * a,
    '3a':          lambda a, b: 3 * a,
    '3b':          lambda a, b: 3 * b,
    'half_a':      lambda a, b: a // 2,
    'half_b':      lambda a, b: b // 2,
    'sum_sq':      lambda a, b: (a + b) ** 2,
    'diff_sq':     lambda a, b: (a - b) ** 2,
    'a_sq_plus_b': lambda a, b: a * a + b,
    'b_sq_plus_a': lambda a, b: b * b + a,
    'a_sq_minus_b':lambda a, b: a * a - b,
    'b_sq_minus_a':lambda a, b: b * b - a,
    'a_sq_plus_b_sq':lambda a, b: a*a + b*b,
    'a_sq_minus_b_sq':lambda a, b: a*a - b*b,
    'mul_plus_sum':lambda a, b: a*b + a + b,
    'mul_minus_sum':lambda a, b: a*b - a - b,
    'mul_plus_a':  lambda a, b: a*b + a,
    'mul_plus_b':  lambda a, b: a*b + b,
    'mul_minus_a': lambda a, b: a*b - a,
    'mul_minus_b': lambda a, b: a*b - b,
    'avg_floor':   lambda a, b: (a + b) // 2,
    'sum_x3':      lambda a, b: 3 * (a + b),
    'diff_x3':     lambda a, b: 3 * (a - b),
    'interleave_ab':lambda a, b: (a // 10) * 1000 + (b // 10) * 100 + (a % 10) * 10 + (b % 10),
    'interleave_ba':lambda a, b: (b // 10) * 1000 + (a // 10) * 100 + (b % 10) * 10 + (a % 10),
    'rev_a_cat_b': lambda a, b: (a % 10) * 1000 + (a // 10) * 100 + (b // 10) * 10 + (b % 10),
    'a_cat_rev_b': lambda a, b: (a // 10) * 1000 + (a % 10) * 100 + (b % 10) * 10 + (b // 10),
    'concat_ab':   lambda a, b: a * 100 + b,
    'concat_ba':   lambda a, b: b * 100 + a,
    'cross_mul':   lambda a, b: (a // 10) * (b // 10) + (a % 10) * (b % 10),
    'cross_mul_r': lambda a, b: (a // 10) * (b % 10) + (a % 10) * (b // 10),
    'det':         lambda a, b: (a // 10) * (b % 10) - (a % 10) * (b // 10),
    'abs_det':     lambda a, b: abs((a // 10) * (b % 10) - (a % 10) * (b // 10)),
    'dig_xor':     lambda a, b: (a // 10 ^ b // 10) * 10 + (a % 10 ^ b % 10),
    'lrot_a':      lambda a, b: (a % 10) * 10 + (a // 10),
    'lrot_b':      lambda a, b: (b % 10) * 10 + (b // 10),
}

transforms = [
    (False, False, False),
    (False, False, True),
    (True,  False, False),
    (True,  False, True),
    (False, True,  False),
    (False, True,  True),
    (True,  True,  False),
    (True,  True,  True),
]


def parse_result_body(ov, op):
    if ov.startswith(op):
        return -1, ov[1:]
    elif ov.startswith('-') and op != '-':
        return -1, ov[1:]
    else:
        return 1, ov


def check_pair_op(perms, lv_chars, rv_chars, sign, body_chars, ffn, tr):
    """Return mask of perms where ffn(lv, rv) == sign * decode(body)"""
    rl, rr, rres = tr
    N = perms.shape[0]
    lv_idx = [ci[c] for c in lv_chars]
    rv_idx = [ci[c] for c in rv_chars]
    body_idx = [ci[c] for c in body_chars]
    if rl:
        lv_idx = lv_idx[::-1]
    if rr:
        rv_idx = rv_idx[::-1]
    a = perms[:, lv_idx[0]] * 10 + perms[:, lv_idx[1]]
    b = perms[:, rv_idx[0]] * 10 + perms[:, rv_idx[1]]
    try:
        raw = ffn(a.astype(np.int64), b.astype(np.int64))
    except Exception:
        return np.zeros(N, dtype=bool)
    # body decode
    rlen = len(body_idx)
    powers = np.array([10**(rlen-1-i) for i in range(rlen)], dtype=np.int64)
    if rres:
        powers = powers[::-1]
    body_digits = perms[:, body_idx].astype(np.int64)
    body_val = (body_digits * powers).sum(axis=1)
    return raw == (sign * body_val)


def find_op_compatible_masks(op, pairs):
    """For each (formula, transform), compute mask of perms compatible with all pairs of this op."""
    results = {}  # (fname, tr) -> mask
    for fname, ffn in formulas.items():
        for tr in transforms:
            mask = np.ones(perms.shape[0], dtype=bool)
            ok = True
            for lv, rv, ov in pairs:
                sign, body = parse_result_body(ov, op)
                # All body chars must be in ci
                if any(c not in ci for c in body):
                    ok = False
                    break
                m = check_pair_op(perms, lv, rv, sign, body, ffn, tr)
                mask &= m
                if not mask.any():
                    ok = False
                    break
            if ok and mask.any():
                results[(fname, tr)] = mask
    return results


t0 = time.time()
print('Computing per-op masks...')
op_masks = {}
for op, pairs in by_op.items():
    op_masks[op] = find_op_compatible_masks(op, pairs)
    print(f'  op={op}: {len(op_masks[op])} (formula, transform) configs with non-empty mask, total support = {sum(m.sum() for m in op_masks[op].values())}')

print(f'Per-op masks computed in {time.time()-t0:.1f}s')

# Find perms where ALL ops have at least one compatible config
# Strategy: for each perm, check if it's in ANY mask of each op
print('Combining across ops...')
all_ops = list(op_masks.keys())
any_compat = {}
for op in all_ops:
    if not op_masks[op]:
        print(f'WARNING: op {op} has no configs')
        break
    union = np.zeros(perms.shape[0], dtype=bool)
    for m in op_masks[op].values():
        union |= m
    any_compat[op] = union
    print(f'  op={op}: union mask has {union.sum()} perms')

# Final: perms in intersection of all op unions
final_mask = np.ones(perms.shape[0], dtype=bool)
for op, m in any_compat.items():
    final_mask &= m
print(f'Final: {final_mask.sum()} perms compatible with all ops (some config each)')

valid_perms = perms[final_mask]
print(f'Showing first 10 valid perms:')
for idx in range(min(10, len(valid_perms))):
    perm = valid_perms[idx]
    m_dict = dict(zip(chars, perm.tolist()))
    print(f'  bij: {m_dict}')
    # For each op, find which configs match
    perm_global_idx = np.where(final_mask)[0][idx]
    op_cfg = {}
    for op in all_ops:
        for (fname, tr), mask in op_masks[op].items():
            if mask[perm_global_idx]:
                op_cfg[op] = (fname, tr)
                break
    print(f'  cfg: {op_cfg}')

    # Now apply to question
    if q_op in op_cfg:
        fname, tr = op_cfg[q_op]
        rl, rr, rres = tr
        ffn = formulas[fname]
        # Operand chars
        op_chars_q = set(q_lv + q_rv)
        missing = op_chars_q - set(m_dict)
        if missing:
            print(f'  Missing chars in question: {missing}')
            free_digits = [d for d in range(10) if d not in m_dict.values()]
            from itertools import permutations as P
            for mp in P(free_digits, len(missing)):
                ext = dict(m_dict)
                ext.update(zip(sorted(missing), mp))
                # decode
                a_chars = q_lv[::-1] if rl else q_lv
                b_chars = q_rv[::-1] if rr else q_rv
                a = ext[a_chars[0]] * 10 + ext[a_chars[1]]
                b = ext[b_chars[0]] * 10 + ext[b_chars[1]]
                r = ffn(a, b)
                inv = {v: k for k, v in ext.items()}
                # try encoding at various lengths
                for rlen in [2, 3, 4]:
                    if r < 0:
                        if abs(r) >= 10**rlen:
                            continue
                        s_body = str(abs(r)).zfill(rlen)
                    else:
                        if r >= 10**rlen:
                            continue
                        s_body = str(r).zfill(rlen)
                    if rres:
                        s_body = s_body[::-1]
                    try:
                        enc = ''.join(inv[int(d)] for d in s_body)
                    except KeyError:
                        continue
                    sign_pref = q_op if r < 0 else ''
                    print(f'   ext={ext}, r={r}, rlen={rlen}, enc={sign_pref+enc}')
        else:
            a_chars = q_lv[::-1] if rl else q_lv
            b_chars = q_rv[::-1] if rr else q_rv
            a = m_dict[a_chars[0]] * 10 + m_dict[a_chars[1]]
            b = m_dict[b_chars[0]] * 10 + m_dict[b_chars[1]]
            r = ffn(a, b)
            inv = {v: k for k, v in m_dict.items()}
            for rlen in [2, 3, 4]:
                if r < 0:
                    if abs(r) >= 10**rlen:
                        continue
                    s_body = str(abs(r)).zfill(rlen)
                else:
                    if r >= 10**rlen:
                        continue
                    s_body = str(r).zfill(rlen)
                if rres:
                    s_body = s_body[::-1]
                try:
                    enc = ''.join(inv[int(d)] for d in s_body)
                except KeyError:
                    continue
                sign_pref = q_op if r < 0 else ''
                print(f'  r={r}, rlen={rlen}, enc={sign_pref+enc}')
