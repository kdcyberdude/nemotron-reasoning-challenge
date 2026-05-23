"""Solve all three ops independently to find shared bij."""
import json, sys
sys.path.insert(0, '/home/kd/Desktop/proj/kaggle/nemotron')

import crypto_brute_fast as F

p = json.loads(open('/home/kd/Desktop/proj/kaggle/nemotron/dataset/problems/d73ef5bf.jsonl').read())
ex = p['examples']

# Build pairs per op
from collections import defaultdict
by_op = defaultdict(list)
for e in ex:
    op = e['input_value'][2]
    lv = e['input_value'][:2]
    rv = e['input_value'][3:]
    res = e['output_value']
    by_op[op].append((lv, rv, res))

print('ops:', list(by_op.keys()))
all_sols = {}
for op, pairs in by_op.items():
    print(f'\n--- op={op!r} ---')
    sols = F.find_per_op_solutions(pairs, None, fixed_bij=None, verbose=False)
    print(f'  {len(sols)} solutions (no sign)')
    # group by op_name
    by_opname = defaultdict(list)
    for s in sols:
        by_opname[s[2]].append(s)
    for opname, slist in by_opname.items():
        print(f'    op_name={opname}: {len(slist)}')
        for s in slist[:3]:
            print('     ', s)
    all_sols[op] = sols

# Try cross-merging
print('\n--- Try cross-merging ---')
ops_list = list(by_op.keys())
def merge(b1, b2):
    m = dict(b1)
    for k,v in b2.items():
        if k in m:
            if m[k]!=v: return None
        else:
            if v in m.values(): return None
            m[k] = v
    return m

# Build pairs
# For each cross combination of ((bij_a, op_a), (bij_b, op_b), (bij_c, op_c))
# Filter
def is_consistent(*sols):
    merged = sols[0][0]
    for s in sols[1:]:
        merged = merge(merged, s[0])
        if merged is None: return None
    return merged

# Find combinations
op1, op2, op3 = ops_list
print(f'op1={op1!r}: {len(all_sols[op1])}')
print(f'op2={op2!r}: {len(all_sols[op2])}')
print(f'op3={op3!r}: {len(all_sols[op3])}')
n_valid = 0
samples = []
for s1 in all_sols[op1]:
    for s2 in all_sols[op2]:
        m12 = merge(s1[0], s2[0])
        if m12 is None: continue
        for s3 in all_sols[op3]:
            m123 = merge(m12, s3[0])
            if m123 is None: continue
            n_valid += 1
            if len(samples) < 10:
                samples.append((s1, s2, s3, m123))

print(f'Total consistent: {n_valid}')
for samp in samples[:5]:
    print('---')
    for s in samp[:3]:
        print(' ', s)
    print('  merged:', samp[3])
