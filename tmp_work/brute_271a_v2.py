#!/usr/bin/env python3
"""Brute search for 271a867c, smart per-bijection approach."""
import json
import sys
import itertools
import numpy as np
from pathlib import Path

PID = "271a867c"
prob = json.loads((Path(__file__).resolve().parents[1] / "dataset" / "problems" / f"{PID}.jsonl").read_text())
print("Q:", repr(prob['question']), "A:", repr(prob['answer']), flush=True)

chars = set()
for e in prob['examples']:
    chars.update(e['input_value']); chars.update(e['output_value'])
chars.update(prob['question']); chars.update(prob['answer'])
ops_signs = set('+-*/=')
data_chars = sorted(chars - ops_signs)
print("Data chars:", data_chars, flush=True)

items = []
for e in prob['examples']:
    iv = e['input_value']; ov = e['output_value']
    op = iv[2]; lv, rv = iv[0:2], iv[3:5]
    items.append((op, lv, rv, ov))

ops_in_ex = set(it[0] for it in items)
q_op = prob['question'][2]
print("ops in ex:", ops_in_ex, "q_op:", q_op, flush=True)

# Big op set including unusual ones
def define_ops():
    ops = {}
    ops['add'] = lambda a,b: a+b
    ops['sub'] = lambda a,b: a-b
    ops['b_minus_a'] = lambda a,b: b-a
    ops['abs_diff'] = lambda a,b: np.abs(a-b)
    ops['mul'] = lambda a,b: a*b
    ops['mul_plus_1'] = lambda a,b: a*b+1
    ops['mul_plus_2'] = lambda a,b: a*b+2
    ops['mul_minus_1'] = lambda a,b: a*b-1
    ops['mul_plus_a'] = lambda a,b: a*b+a
    ops['mul_plus_b'] = lambda a,b: a*b+b
    ops['mul_minus_a'] = lambda a,b: a*b-a
    ops['mul_minus_b'] = lambda a,b: a*b-b
    ops['mul_plus_sum'] = lambda a,b: a*b+a+b
    ops['mul_minus_sum'] = lambda a,b: a*b-(a+b)
    ops['mul_plus_diff'] = lambda a,b: a*b+np.abs(a-b)
    ops['xor'] = lambda a,b: a^b
    ops['or'] = lambda a,b: a|b
    ops['and'] = lambda a,b: a&b
    ops['dbl_sum'] = lambda a,b: 2*(a+b)
    ops['half_sum'] = lambda a,b: (a+b)//2
    ops['pow2_a'] = lambda a,b: a*a
    ops['pow2_b'] = lambda a,b: b*b
    ops['pow2_a_plus_b'] = lambda a,b: a*a+b
    ops['pow2_b_plus_a'] = lambda a,b: b*b+a
    ops['pow2_a_minus_b'] = lambda a,b: a*a-b
    ops['pow2_b_minus_a'] = lambda a,b: b*b-a
    ops['pow2_sum'] = lambda a,b: a*a+b*b
    ops['pow2_diff'] = lambda a,b: a*a-b*b
    ops['sum_pow2'] = lambda a,b: (a+b)*(a+b)
    ops['diff_pow2'] = lambda a,b: (a-b)*(a-b)
    ops['add_plus_1'] = lambda a,b: a+b+1
    ops['add_minus_1'] = lambda a,b: a+b-1
    ops['add_plus_2'] = lambda a,b: a+b+2
    ops['add_plus_3'] = lambda a,b: a+b+3
    return ops

NP_OPS = define_ops()

char_to_idx = {c: i for i, c in enumerate(data_chars)}
n_chars = len(data_chars)

ex_data = []
for op, lv, rv, result in items:
    lv_idx = [char_to_idx[c] for c in lv]
    rv_idx = [char_to_idx[c] for c in rv]
    res_idx = [char_to_idx[c] for c in result]
    ex_data.append((op, lv_idx, rv_idx, res_idx, len(result)))

print("\nBuilding permutation array...", flush=True)
perms = np.array(list(itertools.permutations(range(10))), dtype=np.int8)
N = perms.shape[0]
print(f"N={N}", flush=True)

def get_val(idx_seq, rev):
    if rev:
        idx_seq = list(reversed(idx_seq))
    v = np.zeros(N, dtype=np.int64)
    for c in idx_seq:
        v = v * 10 + perms[:, c].astype(np.int64)
    return v

import time

print("\nFiltering per-example...", flush=True)
t0 = time.time()
# Strategy: keep a global mask. For each example, find any (op_name, tr) compatible per bijection.
# For example ei, op-symbol sym: the set of bijections that work is union over (op_name, tr) of mask[ei, op_name, tr].
# We need consistent (op_name, tr) per sym across examples.

# Per op_sym, build a dict (op_name, tr) -> set of masks (per example) and the intersection across examples of that sym.
per_sym_masks = {}  # sym -> dict[(op_name,tr)] -> mask
sym_to_exs = {}
for i, it in enumerate(items):
    sym_to_exs.setdefault(it[0], []).append(i)

for sym, ex_idxs in sym_to_exs.items():
    # For each (op_name, tr), check it's valid for ALL examples of this sym
    masks = {}
    # for first example, precompute candidates
    first_ei = ex_idxs[0]
    op0, lv_idx0, rv_idx0, res_idx0, res_len0 = ex_data[first_ei]
    # precompute lv/rv vals for both rl/rr
    lv0 = {rl: get_val(lv_idx0, rl) for rl in [False, True]}
    rv0 = {rr: get_val(rv_idx0, rr) for rr in [False, True]}
    tgt0 = {rres: get_val(res_idx0, rres) for rres in [False, True]}

    for op_name, fn in NP_OPS.items():
        for rl in [False, True]:
            for rr in [False, True]:
                for rres in [False, True]:
                    try:
                        raw = fn(lv0[rl], rv0[rr])
                    except Exception:
                        continue
                    max_val = 10**res_len0
                    mask = (raw >= 0) & (raw < max_val) & (raw == tgt0[rres])
                    if not mask.any():
                        continue
                    # Verify with other examples of this sym
                    for ei in ex_idxs[1:]:
                        op_e, lv_idx_e, rv_idx_e, res_idx_e, res_len_e = ex_data[ei]
                        lv_e = get_val(lv_idx_e, rl)
                        rv_e = get_val(rv_idx_e, rr)
                        tgt_e = get_val(res_idx_e, rres)
                        try:
                            raw_e = fn(lv_e, rv_e)
                        except Exception:
                            mask = np.zeros(N, dtype=bool)
                            break
                        max_val_e = 10**res_len_e
                        mask &= (raw_e >= 0) & (raw_e < max_val_e) & (raw_e == tgt_e)
                        if not mask.any():
                            break
                    if mask.any():
                        masks[(op_name, (rl, rr, rres))] = mask
    per_sym_masks[sym] = masks
    print(f"  sym {sym!r}: {len(masks)} surviving (op_name, tr). t={time.time()-t0:.2f}s", flush=True)

print(f"\nPer-sym candidates built. t={time.time()-t0:.2f}s", flush=True)

# Per-sym any mask = union over (op_name, tr) masks
any_masks = {}
for sym, d in per_sym_masks.items():
    am = np.zeros(N, dtype=bool)
    for m in d.values():
        am |= m
    any_masks[sym] = am
    print(f"  any[{sym!r}] = {am.sum()}", flush=True)

global_any = np.ones(N, dtype=bool)
for sym, am in any_masks.items():
    global_any &= am
print(f"  global any = {global_any.sum()}", flush=True)

# For each bijection in global_any, find consistent (op_name, tr) assignment per sym
# and check which one predicts the question answer.
global_idxs = np.where(global_any)[0]
print(f"\nChecking {len(global_idxs)} bijections...", flush=True)

q_lv = prob['question'][0:2]
q_rv = prob['question'][3:5]
q_ans = prob['answer']

def encode_str(v, length, rev, inv):
    if v < 0:
        return None
    s = str(int(v))
    if len(s) > length:
        return None
    s = s.zfill(length)
    if rev:
        s = s[::-1]
    return ''.join(inv[int(d)] for d in s)

# For each bijection idx, find per-sym which (op_name, tr) works
# Then apply to question

def py_ops():
    ops = {}
    ops['add'] = lambda a,b: a+b
    ops['sub'] = lambda a,b: a-b
    ops['b_minus_a'] = lambda a,b: b-a
    ops['abs_diff'] = lambda a,b: abs(a-b)
    ops['mul'] = lambda a,b: a*b
    ops['mul_plus_1'] = lambda a,b: a*b+1
    ops['mul_plus_2'] = lambda a,b: a*b+2
    ops['mul_minus_1'] = lambda a,b: a*b-1
    ops['mul_plus_a'] = lambda a,b: a*b+a
    ops['mul_plus_b'] = lambda a,b: a*b+b
    ops['mul_minus_a'] = lambda a,b: a*b-a
    ops['mul_minus_b'] = lambda a,b: a*b-b
    ops['mul_plus_sum'] = lambda a,b: a*b+a+b
    ops['mul_minus_sum'] = lambda a,b: a*b-(a+b)
    ops['mul_plus_diff'] = lambda a,b: a*b+abs(a-b)
    ops['xor'] = lambda a,b: a^b
    ops['or'] = lambda a,b: a|b
    ops['and'] = lambda a,b: a&b
    ops['dbl_sum'] = lambda a,b: 2*(a+b)
    ops['half_sum'] = lambda a,b: (a+b)//2
    ops['pow2_a'] = lambda a,b: a*a
    ops['pow2_b'] = lambda a,b: b*b
    ops['pow2_a_plus_b'] = lambda a,b: a*a+b
    ops['pow2_b_plus_a'] = lambda a,b: b*b+a
    ops['pow2_a_minus_b'] = lambda a,b: a*a-b
    ops['pow2_b_minus_a'] = lambda a,b: b*b-a
    ops['pow2_sum'] = lambda a,b: a*a+b*b
    ops['pow2_diff'] = lambda a,b: a*a-b*b
    ops['sum_pow2'] = lambda a,b: (a+b)*(a+b)
    ops['diff_pow2'] = lambda a,b: (a-b)*(a-b)
    ops['add_plus_1'] = lambda a,b: a+b+1
    ops['add_minus_1'] = lambda a,b: a+b-1
    ops['add_plus_2'] = lambda a,b: a+b+2
    ops['add_plus_3'] = lambda a,b: a+b+3
    return ops

PY_OPS = py_ops()

results = []
for bidx in global_idxs:
    perm = perms[bidx]
    m = {data_chars[i]: int(perm[i]) for i in range(n_chars)}
    inv = {v: k for k, v in m.items()}

    # Find consistent per-sym (op_name, tr) for this bijection
    sym_ops = {}
    ok = True
    for sym, d in per_sym_masks.items():
        candidates_here = [(k, v) for k, v in d.items() if v[bidx]]
        if not candidates_here:
            ok = False; break
        sym_ops[sym] = [k for k, v in candidates_here]
    if not ok:
        continue

    # Verify all examples
    def check_all(sym_assignment):
        for op, lv, rv, result in items:
            op_name, tr = sym_assignment[op]
            rl, rr, rres = tr
            a = sum(m[c] * 10**(len(lv)-1-i) for i, c in enumerate(lv[::-1] if rl else lv))
            b = sum(m[c] * 10**(len(rv)-1-i) for i, c in enumerate(rv[::-1] if rr else rv))
            try:
                raw = PY_OPS[op_name](a, b)
            except Exception:
                return False
            enc = encode_str(raw, len(result), rres, inv)
            if enc != result:
                return False
        return True

    # Iterate all assignments
    sym_list = list(sym_ops.keys())
    cand_lists = [sym_ops[s] for s in sym_list]
    for combo in itertools.product(*cand_lists):
        sym_assignment = dict(zip(sym_list, combo))
        if check_all(sym_assignment):
            # Now predict question
            if q_op not in sym_assignment:
                continue
            op_name, tr = sym_assignment[q_op]
            rl, rr, rres = tr
            a = sum(m[c] * 10**(len(q_lv)-1-i) for i, c in enumerate(q_lv[::-1] if rl else q_lv))
            b = sum(m[c] * 10**(len(q_rv)-1-i) for i, c in enumerate(q_rv[::-1] if rr else q_rv))
            try:
                raw = PY_OPS[op_name](a, b)
            except Exception:
                continue
            # Try various lengths
            for L in range(1, 5):
                pred = encode_str(raw, L, rres, inv)
                if pred == q_ans:
                    results.append((m, sym_assignment, L, raw, a, b))
                    break

print(f"\nFound {len(results)} solutions matching all examples + question.", flush=True)
for r in results[:5]:
    m, sa, L, raw, a, b = r
    print(f"  bijection={m}", flush=True)
    print(f"  assignment={sa}", flush=True)
    print(f"  q: {a} {q_op} {b} = {raw}, encoded len={L}", flush=True)
    print()

if results:
    print("\n=== FIRST SOLUTION ===", flush=True)
    m, sa, L, raw, a, b = results[0]
    print(f"BIJECTION = {m}", flush=True)
    print(f"OP_CFG = {sa}", flush=True)
else:
    print("No solution. Need to add more ops.", flush=True)
