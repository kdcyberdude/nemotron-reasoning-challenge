"""Inspect what crypto_brute_fast finds per-op."""
import sys
sys.path.insert(0, '.')
import json
import crypto_brute_fast as F
import numpy as np

p = json.loads(open('dataset/problems/b0206bb7.jsonl').read())

# Parse training examples
examples = p['examples']
question = p['question']
by_op = {}
for e in examples:
    iv, ov = str(e['input_value']), str(e['output_value'])
    if len(iv) == 5:
        by_op.setdefault(iv[2], []).append((iv[0:2], iv[3:5], ov))

# operand chars
operand_chars_set = set()
for op, pairs in by_op.items():
    for lv, rv, _ in pairs:
        operand_chars_set.update(lv + rv)

# Sign chars
sign_chars = {}
for op, pairs in by_op.items():
    for lv, rv, res in pairs:
        if res and res[0] == op and op not in operand_chars_set:
            sign_chars[op] = op
for op in by_op:
    if op not in sign_chars and op not in operand_chars_set:
        sign_chars[op] = op

print('sign_chars:', sign_chars)

for op, pairs in by_op.items():
    print(f'\n=== op={op}, pairs={pairs} ===')
    sign = sign_chars.get(op)
    print(f'sign={sign}')
    sols = F.find_per_op_solutions(pairs, sign, fixed_bij=None, verbose=False)
    print(f'Found {len(sols)} solutions')
    for i, (bij, tr, op_name) in enumerate(sols[:5]):
        print(f'  {i}: bij={bij}, tr={tr}, op_formula={op_name}')

# Find unique bijections across all
print('\n\n=== Cross-merge check ===')
# Get bijection for each op (limit)
op_sols = {}
for op in by_op:
    pairs = by_op[op]
    sign = sign_chars.get(op)
    sols = F.find_per_op_solutions(pairs, sign, fixed_bij=None, verbose=False)
    op_sols[op] = sols

# Cross intersect
ops_list = list(by_op.keys())
print('ops_list:', ops_list)
# Match * solutions (3) with each + and - solution
star_sols = op_sols['*']
print(f'star: {len(star_sols)}')

for star_idx, (sb, sr, sn) in enumerate(star_sols):
    print(f'\nStar solution {star_idx}: bij={sb}, transform={sr}, formula={sn}')
    # Check + and - compatibility
    for op in ['+', '-']:
        if op not in op_sols:
            continue
        compat = []
        for (pb, pr, pn) in op_sols[op]:
            # check bij compat
            ok = True
            for c, d in pb.items():
                if c in sb and sb[c] != d:
                    ok = False
                    break
            # also check inverse
            if ok:
                merged = dict(sb)
                for c, d in pb.items():
                    if c not in merged:
                        if d in merged.values():
                            ok = False
                            break
                        merged[c] = d
            if ok:
                compat.append((pb, pr, pn))
        print(f'  op={op}: {len(compat)} compatible / {len(op_sols[op])} total')
        for cb, cr, cn in compat[:3]:
            print(f'    {cn} tr={cr} bij={cb}')
