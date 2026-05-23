#!/usr/bin/env python3
"""Brute search for 271a867c with single bijection across all ops."""
import json
import sys
import itertools
import numpy as np
from pathlib import Path

PID = "271a867c"
prob = json.loads((Path(__file__).resolve().parents[1] / "dataset" / "problems" / f"{PID}.jsonl").read_text())
print("Q:", repr(prob['question']), "A:", repr(prob['answer']))
for e in prob['examples']:
    print("  ", repr(e['input_value']), "->", repr(e['output_value']))

# Collect chars
chars = set()
for e in prob['examples']:
    chars.update(e['input_value']); chars.update(e['output_value'])
chars.update(prob['question']); chars.update(prob['answer'])
ops_signs = set('+-*/=')
data_chars = sorted(chars - ops_signs)
print("Data chars:", data_chars, "count:", len(data_chars))

# Per-example: lv,rv,op,result. We need to find a single bijection chars->0..9 and per-op (transform, op_fn) such that:
#   decode(lv, rl) op decode(rv, rr) = decode(result, rres) [where decode reverses if needed]

# Get all examples plus question (without answer)
items = []
for e in prob['examples']:
    iv = e['input_value']
    ov = e['output_value']
    op = iv[2]
    lv, rv = iv[0:2], iv[3:5]
    items.append((op, lv, rv, ov))

print("Items:")
for it in items:
    print(" ", it)

# Distinct ops in examples
ops_in_ex = set(it[0] for it in items)
q_op = prob['question'][2]
print("ops in ex:", ops_in_ex, "q_op:", q_op)

# Now let's enumerate ops first
# define list of candidate op kernels (Python ints, not numpy)
def define_ops():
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
    ops['mod'] = lambda a,b: a%b if b else None
    ops['floordiv'] = lambda a,b: a//b if b else None
    ops['b_mod_a'] = lambda a,b: b%a if a else None
    ops['b_floordiv_a'] = lambda a,b: b//a if a else None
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
    ops['cross_mul'] = lambda a,b: (a//10)*(b//10)+(a%10)*(b%10)
    ops['concat_fwd'] = lambda a,b: int(str(a)+str(b)) if a>=0 and b>=0 else None
    return ops

OPS = define_ops()
TRANSFORMS = list(itertools.product([False, True], repeat=3))

def encode(v, target_len, rev):
    """Encode value v into target_len digits, reversed if rev."""
    if v is None or v < 0:
        return None
    s = str(v)
    if len(s) > target_len:
        return None
    s = s.zfill(target_len)
    if rev:
        s = s[::-1]
    return s  # digit string

def decode(s, m, rev):
    try:
        ds = [m[c] for c in s]
    except KeyError:
        return None
    if rev:
        ds = ds[::-1]
    v = 0
    for d in ds:
        v = v*10 + d
    return v

def fits(item, m, inv, op_name, tr):
    """Check if item works with given map and op_name+transform."""
    op, lv, rv, result = item
    rl, rr, rres = tr
    a = decode(lv, m, rl)
    b = decode(rv, m, rr)
    if a is None or b is None:
        return False
    try:
        raw = OPS[op_name](a, b)
    except Exception:
        return False
    if raw is None or raw < 0:
        return False
    # encode raw to len(result) with rres
    enc = encode(raw, len(result), rres)
    if enc is None:
        return False
    # check matches result chars: each digit must map to result char per inv
    for d_char, r_char in zip(enc, result):
        d = int(d_char)
        if d not in inv or inv[d] != r_char:
            return False
    return True

# Try every bijection - that's 10! = 3.6M. Too slow in pure python. Let's use a smarter approach.
# For each op, we can vectorize via numpy as in brute_fast.

# Build numpy versions
def define_np_ops():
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
    ops['cross_mul'] = lambda a,b: (a//10)*(b//10)+(a%10)*(b%10)
    return ops

NP_OPS = define_np_ops()

# For each example, find candidate (bijection, op_name, transform) using vectorization
# We test all P(10,k) where k <= 10. Since k=10, 10! = 3628800
# For each item, the chars used count <= 9 (2+2+result chars). Use itertools.permutations(range(10), 10) but precompute per-item.

# Strategy: enumerate all 10! bijections (3.6M), for each example test all op_names x transforms.
# This is too slow. Better: for each pair (op, transform), find all bijections that satisfy that example.
# Then intersect across examples.

# Alternative: for each (op_name, transform) per op-symbol, find candidate bijections.
# But ops can differ per op-symbol. So we have ops_in_ex = {'+', '-', '*'}.

# Plan:
# 1. For each example, for each (op_name, tr) candidate, compute the set of bijections that satisfy it (as masks)
# 2. Across examples with same op-symbol: intersect
# 3. Across op-symbols: must share bijection

# Bijection space: 10! = 3.6M. We need a fast representation.
# Use numpy: enumerate permutations as int8 arrays.

# Actually, for each example, we only need <= 9 chars. We can enumerate P(10, k) bijections over the chars used in that example.
# The chars used per example may differ.

# OK let's just do it: for each example, for each op_name, transform, find all (bijection, op_name, transform) tuples. Then merge.

# Simpler approach: enumerate all 10! bijections once. For each, check all examples (cheap).
# We test ~3.6M bijections. For each bijection, we evaluate (a,b) for each example, then try each op.

print("\n=== Enumerating bijections ===")
import time

# Pre-build int arrays for chars
char_to_idx = {c: i for i, c in enumerate(data_chars)}
n_chars = len(data_chars)
print(f"n_chars={n_chars}")

# Per example, get char-index sequences for lv, rv, result, plus op and result_len
ex_data = []
for op, lv, rv, result in items:
    lv_idx = [char_to_idx[c] for c in lv]
    rv_idx = [char_to_idx[c] for c in rv]
    res_idx = [char_to_idx[c] for c in result]
    ex_data.append((op, lv_idx, rv_idx, res_idx, len(result)))

# Vectorize: build all bijection arrays at once (3.6M x 10)
print("Building permutation array (3.6M x 10)...")
t0 = time.time()
perms = np.array(list(itertools.permutations(range(10))), dtype=np.int8)
print(f"  perms.shape={perms.shape}, time={time.time()-t0:.2f}s")

N = perms.shape[0]

# For each example, decode lv and rv arrays under each transform
def get_val(idx_seq, perms, rev):
    """Compute value for each bijection. idx_seq is list of char indices."""
    if rev:
        idx_seq = list(reversed(idx_seq))
    v = np.zeros(N, dtype=np.int64)
    for c in idx_seq:
        v = v * 10 + perms[:, c].astype(np.int64)
    return v

def get_target(res_idx, perms, rev):
    """Compute target value for the result string under reversed-or-not."""
    if rev:
        res_idx = list(reversed(res_idx))
    v = np.zeros(N, dtype=np.int64)
    for c in res_idx:
        v = v * 10 + perms[:, c].astype(np.int64)
    return v

# For each transform, precompute (lv_val, rv_val, target_val) for each example
# Then for each (op_name, tr): mask = (op(lv_val, rv_val) == target_val) and (no leading zero unless target=0)
# Aggregate across examples.

# Per-op-symbol candidates: list of (op_name, tr) for which lv,rv,result lens work
# We need to constrain by result length too.

# Total mask = intersection of per-example masks. For each example, we choose (op_name, tr) belonging to its op-symbol.
# But (op_name, tr) for a given op-symbol must be consistent across examples of that op-symbol.
# So we iterate per-op-symbol over (op_name, tr) candidates.

# Step 1: per (example, transform), precompute lv_val and rv_val arrays
# Step 2: per (example, transform_result), precompute target_val arrays
# Step 3: for each combo of (op_name+, tr+) for '+', (op_name-, tr-) for '-', (op_name*, tr*) for '*':
#         compute mask per example then intersect.

# To make this tractable: per op-symbol, find candidate masks (over bijections) for each (op_name, tr).
# Then for each op-symbol, intersect across examples of that op-symbol to get the union of viable (op_name, tr).

# Step A: for each example, build a dict mapping (op_name, tr) -> mask array (bool, N).
print("\nComputing per-example masks...")
t0 = time.time()
per_ex_candidates = []  # list of dicts: (op_name, tr) -> mask
for ei, (op, lv_idx, rv_idx, res_idx, res_len) in enumerate(ex_data):
    cand = {}
    # Precompute lv_val and rv_val for tr_lv and tr_rv
    lv_vals = {}
    rv_vals = {}
    for rl in [False, True]:
        lv_vals[rl] = get_val(lv_idx, perms, rl)
    for rr in [False, True]:
        rv_vals[rr] = get_val(rv_idx, perms, rr)
    # Precompute target value for tr_result
    targets = {}
    for rres in [False, True]:
        targets[rres] = get_target(res_idx, perms, rres)
    # Now for each op_name and tr (rl, rr, rres)
    for op_name, fn in NP_OPS.items():
        for rl in [False, True]:
            for rr in [False, True]:
                for rres in [False, True]:
                    a = lv_vals[rl]
                    b = rv_vals[rr]
                    try:
                        raw = fn(a, b)
                    except Exception:
                        continue
                    # raw must be non-negative
                    # encode raw to res_len digits (no overflow)
                    # raw's value must equal target[rres] when written with res_len digits (reversed or not)
                    # Since we computed targets[rres] from chars directly, the target_val is the integer formed by reading the chars in the appropriate direction.
                    # But the "raw" value as is, no reversal. We need: raw == target when both written naturally.
                    # If rres=True: result chars reversed THEN compute value. target[rres=True] = int(reversed_chars).
                    # The encode rule: str(raw).zfill(res_len), then if rres reverse. We need that encoded string to match result chars.
                    # Equivalently:
                    #   if not rres: target[False] == raw and len(str(raw)) <= res_len (with leading zeros allowed in chars)
                    #   if rres: target[True] == raw (because target[True] is value of reversed chars, which is the natural value)
                    # Wait, more carefully:
                    # The protocol: encode(raw, res_len, rres) = digit string. zfill(res_len) first, then if rres reverse.
                    # So if rres=False: digit string is str(raw).zfill(res_len). For chars to match res_chars, we need:
                    #   for i in range(res_len): digit_str[i] == perms[r, c_i] (where c_i = res_idx[i])
                    #   i.e., the value of res_idx with rev=False == raw, AND raw has at most res_len digits.
                    # If rres=True: digit string is reversed str(raw).zfill(res_len). So:
                    #   digit_str = str(raw).zfill(res_len)[::-1]
                    #   for i in range(res_len): digit_str[i] == perms[r, res_idx[i]]
                    #   equivalently: str(raw).zfill(res_len)[i] == perms[r, res_idx[res_len-1-i]] for all i
                    #   i.e., the value of res_idx with rev=True == raw and raw has at most res_len digits.
                    # So in both cases: target[rres] == raw and raw has <= res_len digits.
                    # And raw must be >= 0.
                    max_val = 10**res_len
                    mask = (raw >= 0) & (raw < max_val) & (raw == targets[rres])
                    if mask.any():
                        cand[(op_name, (rl, rr, rres))] = (mask, op)
    per_ex_candidates.append(cand)
    print(f"  ex{ei} ({op}): {len(cand)} (op_name, tr) candidates, masks built. time={time.time()-t0:.2f}s")

print(f"\nTotal per-ex candidates: {[len(c) for c in per_ex_candidates]}, t={time.time()-t0:.2f}s")

# Step B: For each op-symbol, find (op_name, tr) consistent across all examples of that symbol
op_symbols = list(ops_in_ex)
print(f"\nOp symbols: {op_symbols}")
op_sym_to_ex_idx = {s: [] for s in op_symbols}
for i, it in enumerate(items):
    op_sym_to_ex_idx[it[0]].append(i)
print("op_sym -> ex_idx:", op_sym_to_ex_idx)

# Per op-symbol, for each (op_name, tr), AND the masks across all examples of that symbol
print("\nMerging within op-symbol...")
per_op_sym_cands = {}  # op_sym -> dict[(op_name, tr)] -> mask
for sym in op_symbols:
    ex_idxs = op_sym_to_ex_idx[sym]
    # candidates that appear in ALL examples
    common = None
    for ei in ex_idxs:
        s = set(per_ex_candidates[ei].keys())
        if common is None:
            common = s
        else:
            common &= s
    print(f"  op {sym!r}: {len(common)} common (op_name, tr) candidates across {len(ex_idxs)} examples")
    merged = {}
    for key in common:
        mask = None
        for ei in ex_idxs:
            m, _ = per_ex_candidates[ei][key]
            if mask is None:
                mask = m.copy()
            else:
                mask &= m
        if mask.any():
            merged[key] = mask
    per_op_sym_cands[sym] = merged
    print(f"  op {sym!r}: {len(merged)} survive after AND")

# Step C: across op-symbols, intersect on bijections
print("\nIntersecting across op-symbols...")
syms = list(per_op_sym_cands.keys())
print(f"  syms order: {syms}")

# Find bijections that have at least one (op_name,tr) per op-symbol such that mask is True.
# Simpler: for each combination of (key_per_sym), AND all masks. If any bijection in result, record.
import itertools as it_

# Compute per-op-symbol "any" mask first
any_masks = {}
for sym, d in per_op_sym_cands.items():
    if not d:
        any_masks[sym] = np.zeros(N, dtype=bool)
    else:
        any_mask = np.zeros(N, dtype=bool)
        for m in d.values():
            any_mask |= m
        any_masks[sym] = any_mask
    print(f"  op {sym!r}: any_mask count = {any_masks[sym].sum()}")

global_any = np.ones(N, dtype=bool)
for sym in syms:
    global_any &= any_masks[sym]
print(f"  global any-bijection candidates: {global_any.sum()}")

if global_any.sum() == 0:
    print("\nFAILED: no bijection satisfies all examples with current op set")
    sys.exit(1)

# Now find consistent (op_name, tr) assignment per op-symbol for some bijection
# For each combination of (op_name, tr) per op-symbol, intersect their masks
print("\nFinding consistent (op_name, tr) assignment...")
solutions = []
sym_cand_lists = [list(per_op_sym_cands[s].items()) for s in syms]
for combo in it_.product(*sym_cand_lists):
    mask = np.ones(N, dtype=bool)
    for (key, m) in combo:
        mask &= m
    if mask.any():
        solutions.append((combo, mask, mask.sum()))

solutions.sort(key=lambda x: -x[2])
print(f"Found {len(solutions)} consistent (op_name,tr) combos. Top 10:")
for combo, mask, count in solutions[:10]:
    print(f"  count={count}: {[(s, k) for s, (k, _) in zip(syms, combo)]}")

# Now use top solution and check question
def encode_str(v, length, rev, inv):
    if v is None or v < 0:
        return None
    s = str(v)
    if len(s) > length:
        return None
    s = s.zfill(length)
    if rev:
        s = s[::-1]
    return ''.join(inv[int(d)] for d in s)

print("\n=== Checking question ===")
q_op_sym = prob['question'][2]
q_lv, q_rv = prob['question'][0:2], prob['question'][3:5]
q_ans = prob['answer']

# Take the top solution; for each bijection in its mask, try lengths and see if result matches q_ans
import time
checked = 0
matches = []
for combo, mask, count in solutions[:50]:
    # combo: list of ((op_name, tr), mask) aligned with syms
    sym_to_op_tr = {s: combo[i][0] for i, s in enumerate(syms)}
    if q_op_sym not in sym_to_op_tr:
        continue
    op_name, tr = sym_to_op_tr[q_op_sym]
    rl, rr, rres = tr
    op_fn = OPS[op_name]
    bidx_arr = np.where(mask)[0]
    for bidx in bidx_arr[:5000]:
        checked += 1
        perm = perms[bidx]  # array of len 10: char_idx i -> digit perm[i]
        m = {data_chars[i]: int(perm[i]) for i in range(n_chars)}
        inv = {v: k for k, v in m.items()}
        # decode q_lv, q_rv
        lv_v = sum(m[c] * 10**(len(q_lv)-1-i) for i, c in enumerate(q_lv[::-1] if rl else q_lv))
        rv_v = sum(m[c] * 10**(len(q_rv)-1-i) for i, c in enumerate(q_rv[::-1] if rr else q_rv))
        try:
            raw = op_fn(lv_v, rv_v)
        except Exception:
            continue
        if raw is None:
            continue
        # Try various output lengths
        for tgt_len in range(1, 5):
            enc = encode_str(raw, tgt_len, rres, inv)
            if enc == q_ans:
                matches.append((bidx, sym_to_op_tr, tgt_len))
                break
    if matches:
        print(f"Found {len(matches)} bijections matching question with combo {[(s, sym_to_op_tr[s]) for s in syms]}")
        for bidx, op_tr, tgt_len in matches[:3]:
            perm = perms[bidx]
            m = {data_chars[i]: int(perm[i]) for i in range(n_chars)}
            print(f"  bidx={bidx}: bijection={m}, op_tr={op_tr}, tgt_len={tgt_len}")
        break

print(f"\nTotal bijections checked: {checked}")
print(f"Matches: {len(matches)}")
