"""Brute force check for specific failing problem."""
import json, time
from itertools import permutations, product as iproduct

def dw(a, b, fn):
    sa, sb = str(a), str(b)
    n = max(len(sa), len(sb))
    sa = sa.zfill(n); sb = sb.zfill(n)
    return int(''.join(str(fn(int(x), int(y)) % 10) for x, y in zip(sa, sb)))

OP_NAMES = [
    "add", "abs_diff", "mul", "concat", "rev_concat",
    "sub", "rev_sub", "min_op", "max_op", "floordiv", "mod",
    "dxor", "dor", "dand",
]
OP_FNS = [
    lambda a, b: a + b,
    lambda a, b: abs(a - b),
    lambda a, b: a * b,
    lambda a, b: a * 100 + b,
    lambda a, b: b * 100 + a,
    lambda a, b: a - b if a >= b else None,
    lambda a, b: b - a if b >= a else None,
    lambda a, b: min(a, b),
    lambda a, b: max(a, b),
    lambda a, b: a // b if b > 0 else None,
    lambda a, b: a % b if b > 0 else None,
    lambda a, b: dw(a, b, lambda x, y: x ^ y),
    lambda a, b: dw(a, b, lambda x, y: x | y),
    lambda a, b: dw(a, b, lambda x, y: x & y),
]
N_OPS = len(OP_FNS)

def rev_d(v):
    return int(str(v)[::-1]) if (v is not None and v >= 0) else None

def decode(s, mapping):
    v = 0
    for c in s:
        if c not in mapping:
            return None
        v = v * 10 + mapping[c]
    return v

def check_all(examples, op_map, use_rev, mapping):
    for lv_str, op_ch, rv_str, res_str in examples:
        lv = decode(lv_str, mapping)
        rv = decode(rv_str, mapping)
        if lv is None or rv is None:
            return False
        raw = OP_FNS[op_map[op_ch]](lv, rv)
        if raw is None or raw < 0:
            return False
        result_val = rev_d(raw) if use_rev else raw
        rd_str = str(result_val)
        if len(rd_str) != len(res_str):
            return False
        for c, d in zip(res_str, rd_str):
            if mapping.get(c) != int(d):
                return False
    return True

# Problem 00c032a8
# All examples (including oracle first)
BT = chr(96)  # backtick
BS = '\\'     # backslash
examples = [
    # oracle first: lv='))', op='!', rv='\\)', gold='\\^?'
    ('))', '!', BS + ')', BS + '^?'),
    # regular examples:
    ('}' + BT, ']', '?(', '())'),
    ('}#', '<', ')' + BS, '#?'),
    ('?(', '!', '&&', '#@@#'),
    ('(?', '!', '@' + BT, ')#))'),
]

# Collect all digit symbols (non-op)
op_chars = {']', '<', '!'}
all_digit_syms = set()
for lv, op, rv, res in examples:
    for c in lv + rv + res:
        if c not in op_chars:
            all_digit_syms.add(c)

syms = sorted(all_digit_syms)
print(f'Digit symbols ({len(syms)}): {syms}')
print(f'Op chars: {sorted(op_chars)}')

n = len(syms)

t0 = time.time()
found_count = 0
checked = 0

# Try all 14^3 op assignments
for op_perm in iproduct(range(N_OPS), repeat=3):
    op_map = {']': op_perm[0], '<': op_perm[1], '!': op_perm[2]}

    # Quick feasibility: oracle example with '!' op must give 3-char result
    # '!' = op_perm[2]
    # Oracle: lv=11*d_), rv=10*d_\+d_). Result must be 3 chars.
    # '!'-feasible for 3-char: mul, add, some others
    op_idx_excl = op_perm[2]
    if op_idx_excl == 3 or op_idx_excl == 4:  # concat or rev_concat always gives 4 chars for 2-digit ops
        continue

    for use_rev in (False, True):
        for perm in permutations(range(10), n):
            mapping = dict(zip(syms, perm))
            checked += 1
            if check_all(examples, op_map, use_rev, mapping):
                found_count += 1
                op_names_used = {k: OP_NAMES[v] for k, v in op_map.items()}
                print(f'SOLUTION! ops={op_names_used} use_rev={use_rev}')
                print(f'  mapping={mapping}')
                if found_count >= 3:
                    break
        if found_count >= 3:
            break
    if found_count >= 3:
        break

    if time.time() - t0 > 30:
        print(f'Timeout after {checked} checks')
        break

if found_count == 0:
    print(f'No solution in {time.time()-t0:.1f}s, checked {checked} assignments')
