#!/usr/bin/env python3
"""Find bijection for 239771fb.

Digit chars (10): '"', '#', '$', "'", ')', '/', '>', '{', '|', '}'
Op chars: '}' (also a digit symbol), '?', '\\'

For each permutation of digits 0..9 assigned to the 10 digit chars,
check all examples with various op interpretations.
"""
import itertools
import numpy as np
import sys

EXAMPLES = [
    ('$)', '}', '/)', '$}'),
    ('">', '?', "#'", '|/>'),
    ('#|', '}', '$>', '))}'),
    ("'|", '?', '#$', '${'),
    ('$#', '\\', '#>', '$#)>'),
]

DIGIT_CHARS = sorted(['"', '#', '$', "'", ')', '/', '>', '{', '|', '}'])

# Operations to try (defined in terms of left value a and right value b)
OPS = {
    'add': lambda a, b: a + b,
    'sub': lambda a, b: a - b,
    'mul': lambda a, b: a * b,
    'xor': lambda a, b: a ^ b,
    'or':  lambda a, b: a | b,
    'and': lambda a, b: a & b,
    'b-a': lambda a, b: b - a,
    'mod': lambda a, b: a % b if b else -1,
    'b%a': lambda a, b: b % a if a else -1,
    'floordiv': lambda a, b: a // b if b else -1,
    'b//a': lambda a, b: b // a if a else -1,
    'a+b+1': lambda a, b: a + b + 1,
    'a+b-1': lambda a, b: a + b - 1,
    'a-b+1': lambda a, b: a - b + 1,
    'a-b-1': lambda a, b: a - b - 1,
    'b-a+1': lambda a, b: b - a + 1,
    'b-a-1': lambda a, b: b - a - 1,
    'a*b+1': lambda a, b: a * b + 1,
    'a*b-1': lambda a, b: a * b - 1,
    'a*b+a': lambda a, b: a * b + a,
    'a*b-a': lambda a, b: a * b - a,
    'a*b+b': lambda a, b: a * b + b,
    'a*b-b': lambda a, b: a * b - b,
    'a*b+a+b': lambda a, b: a * b + a + b,
    'a*b-a-b': lambda a, b: a * b - a - b,
    'a^2+b': lambda a, b: a*a + b,
    'b^2+a': lambda a, b: b*b + a,
    'a^2-b': lambda a, b: a*a - b,
    'b^2-a': lambda a, b: b*b - a,
    '(a+b)^2': lambda a, b: (a+b)**2,
    '(a-b)^2': lambda a, b: (a-b)**2,
    'a^2+b^2': lambda a, b: a*a + b*b,
    'a^2-b^2': lambda a, b: a*a - b*b,
    'concat_ab': lambda a, b: a*100 + b,
    'concat_ba': lambda a, b: b*100 + a,
    '2a+b': lambda a, b: 2*a + b,
    'a+2b': lambda a, b: a + 2*b,
    '2a-b': lambda a, b: 2*a - b,
    '2b-a': lambda a, b: 2*b - a,
    'max': max,
    'min': min,
    'absdiff': lambda a, b: abs(a-b),
    '3a': lambda a, b: 3*a,
    '3b': lambda a, b: 3*b,
    'dig_xor': lambda a, b: ((a//10) ^ (b//10))*10 + ((a%10) ^ (b%10)),
    'dig_or': lambda a, b: ((a//10) | (b//10))*10 + ((a%10) | (b%10)),
    'dig_and': lambda a, b: ((a//10) & (b//10))*10 + ((a%10) & (b%10)),
}

# Try each (op_for_}, op_for_?, op_for_\) combination
# But first, find candidate bijections from single ops

def decode(s, bij):
    """Decode symbol string to integer."""
    n = 0
    for c in s:
        n = n*10 + bij[c]
    return n

def encode(v, length, inv):
    if v is None or v < 0:
        return None
    if length is None:
        s = str(v)
    else:
        s = str(v).zfill(length)
        if len(s) > length:
            return None
    try:
        return ''.join(inv[int(d)] for d in s)
    except (KeyError, ValueError):
        return None

# For each operation that could be op '}'  (used in examples 1, 3):
# example 1: $) } /) => $}
# example 3: #| } $> => ))}

# For each operation that could be op '?' (used in examples 2, 4):
# example 2: "> ? #' => |/>
# example 4: '| ? #$ => ${

# For each operation that could be op '\' (used in example 5):
# example 5: $# \ #> => $#)>

# Find all bijections such that all op assignments are consistent.

# This is too many: 10! = 3.6M permutations * 47 ops^3 = too much
# Use numpy vectorization.

import numpy as np

PERMS = np.array(list(itertools.permutations(range(10), 10)), dtype=np.int8)
print(f'Bijections: {len(PERMS)}', flush=True)

c2i = {c: i for i, c in enumerate(DIGIT_CHARS)}

def get_digits(s, perms):
    """Return perms[:, idx] for each char in s, shape (N, len(s))."""
    return perms[:, [c2i[c] for c in s]]

def num_from_digits(d):
    """d shape (N, L), return N-array of decimal value."""
    n = np.zeros(len(d), dtype=np.int64)
    for i in range(d.shape[1]):
        n = n*10 + d[:, i]
    return n

# Precompute for each example: lv, rv, output as numpy arrays
ex_data = []
for l, op, r, out in EXAMPLES:
    lv = num_from_digits(get_digits(l, PERMS))
    rv = num_from_digits(get_digits(r, PERMS))
    out_val = num_from_digits(get_digits(out, PERMS))
    out_len = len(out)
    ex_data.append((op, lv, rv, out_val, out_len))

# For each op, find which permutations satisfy each example
# For op '}': examples 1, 3 must hold
# For op '?': examples 2, 4 must hold
# For op '\': example 5 must hold

# Group examples by op
op_examples = {'}': [], '?': [], '\\': []}
for i, (l, op, r, out) in enumerate(EXAMPLES):
    op_examples[op].append(i)

# For each operation candidate, find permutations consistent with each op's examples
# Then intersect across ops.

# Find perms valid for each (op_for_}, op_for_?, op_for_\) combo:
print('Searching...', flush=True)

# Compute per-op masks
import time
t0 = time.time()

# For each numerical operation, compute mask of perms where ALL examples with that op match
def compute_op_mask(op_name, op_fn, examples_idx):
    """Return mask shape (N,) of perms where op_fn explains all examples in examples_idx."""
    mask = np.ones(len(PERMS), dtype=bool)
    for ei in examples_idx:
        _, lv, rv, out_val, out_len = ex_data[ei]
        try:
            # Use object arithmetic for safety with overflow
            with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
                result = op_fn(lv, rv)
            if isinstance(result, (int, np.integer)):
                result = np.full(len(PERMS), result, dtype=np.int64)
            result = np.asarray(result, dtype=np.int64)
        except Exception:
            return np.zeros(len(PERMS), dtype=bool)
        # Must equal out_val AND be representable in out_len digits (allow zero-pad)
        max_val = 10**out_len - 1
        valid = (result >= 0) & (result <= max_val) & (result == out_val)
        mask &= valid
        if not mask.any():
            return mask
    return mask

# For each op-symbol, find candidate operations
masks_by_op = {}  # op_symbol -> {op_name: mask}
for op_sym, ei_list in op_examples.items():
    if not ei_list:
        continue
    candidates = {}
    for op_name, op_fn in OPS.items():
        m = compute_op_mask(op_name, op_fn, ei_list)
        if m.any():
            candidates[op_name] = m
    masks_by_op[op_sym] = candidates
    print(f'  op {op_sym!r}: {len(candidates)} candidate ops with some matches', flush=True)
    for nm, m in candidates.items():
        c = int(m.sum())
        if c > 0 and c < 1000:
            print(f'    {nm}: {c} bijections')

print(f'Phase 1 done: {time.time()-t0:.2f}s', flush=True)

# Now combine: for each (op_}, op_?, op_\) triple, intersect masks
print('Combining...', flush=True)
found = []
for op1_name, m1 in masks_by_op['}'].items():
    for op2_name, m2 in masks_by_op['?'].items():
        m12 = m1 & m2
        if not m12.any():
            continue
        for op3_name, m3 in masks_by_op['\\'].items():
            m_all = m12 & m3
            if m_all.any():
                idxs = np.where(m_all)[0]
                for idx in idxs[:5]:  # at most 5 bij per op-triple
                    bij_arr = PERMS[idx]
                    bij = {DIGIT_CHARS[i]: int(bij_arr[i]) for i in range(10)}
                    found.append((op1_name, op2_name, op3_name, bij))
                    if len(found) >= 50:
                        break
            if len(found) >= 50:
                break
        if len(found) >= 50:
            break
    if len(found) >= 50:
        break
print(f'Found {len(found)} candidate solutions in {time.time()-t0:.2f}s', flush=True)
for op1, op2, op3, bij in found[:20]:
    # Predict question
    q_l, q_op, q_r = '"\'', '}', '|"'
    if q_op == '}':
        op_fn = OPS[op1]
    elif q_op == '?':
        op_fn = OPS[op2]
    else:
        op_fn = OPS[op3]
    lv = bij[q_l[0]]*10 + bij[q_l[1]]
    rv = bij[q_r[0]]*10 + bij[q_r[1]]
    res = op_fn(lv, rv)
    inv = {v: k for k, v in bij.items()}
    # try 2 and 3 length encoding
    s_str = str(res).zfill(3) if res >= 0 else None
    enc = None
    if res is not None and res >= 0:
        try:
            enc3 = ''.join(inv[int(d)] for d in str(res).zfill(3))
        except (KeyError, ValueError):
            enc3 = None
        enc = enc3
    print(f'  }}={op1} ?={op2} \\={op3}  | Q result={res} encoded(L=3)={enc!r}  bij={bij}')
