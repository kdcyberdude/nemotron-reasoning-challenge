import itertools

# Multiple bij solutions for ex1 if op = mul.
# Now we need to find ones that ALSO satisfy ex2 and ex3.

# Ex2: |? OP {| = (|  (op '<')
# Ex3: ?( OP &/ = ]]{  (op '`')

# We need to find a bij that works for ALL examples AND gives a "nice" answer for Q.
# Let me search exhaustively across bij + ops + transforms.

import sys
sys.path.insert(0, '/home/kd/Desktop/proj/kaggle/nemotron')

# Define a rich set of ops
def parse(s, bij):
    n = 0
    for c in s:
        n = n*10 + bij[c]
    return n

def encode(n, bij_inv, target_len=None):
    """Encode n as a string. If target_len given, zero-pad. Returns None if impossible."""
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
        # Pad with bij_inv[0]
        if 0 not in bij_inv: return None
        s = bij_inv[0] * (target_len - len(s)) + s
    return s

OPS = {
    'add': lambda a, b: a + b,
    'sub': lambda a, b: a - b,
    'mul': lambda a, b: a * b,
    'absdiff': lambda a, b: abs(a - b),
    'floordiv': lambda a, b: a // b if b != 0 else None,
    'mod': lambda a, b: a % b if b != 0 else None,
    'avg_floor': lambda a, b: (a + b) // 2,
    'avg_ceil': lambda a, b: (a + b + 1) // 2,
    'dbl_sum': lambda a, b: 2 * (a + b),
    'b_minus_a': lambda a, b: b - a,
    'triple_sum_a': lambda a, b: 3 * a + b,  # not standard
}

# Better: enumerate bij first that works for ex1 with mul (forces structure)
# Then verify ex2 and ex3 with various ops

EX = [
    ('||', '|?', '|?', '?(', ),  # placeholder
]

# Just do it directly:
import json
p = json.loads(open('/home/kd/Desktop/proj/kaggle/nemotron/dataset/problems/5e95a417.jsonl').read())
ex = p['examples']

# Build all possible bijections by:
# - all distinct chars from examples (we know 8 known + maybe '>')
# - try all permutations of 10 digits assigned to 8 chars
known_chars = set()
op_chars = set()
for e in ex:
    iv, ov = e['input_value'], e['output_value']
    op_chars.add(iv[2])
    for c in iv:
        if c != iv[2]: known_chars.add(c)
    for c in ov:
        known_chars.add(c)
for c in p['question']:
    if c != p['question'][2]: known_chars.add(c)
op_chars.add(p['question'][2])

known_chars = sorted(known_chars)
print('Known chars:', known_chars)
print('Op chars:', op_chars)
# 8 chars - need bijection 8 -> 10 digits

# For each example, identify which operation could produce it given a bij
def try_op(op_func, lv_str, rv_str, result_str, bij, transforms):
    """Try op with given transforms (rev_lv, rev_rv, rev_result, zero_pad_len)"""
    rev_lv, rev_rv, rev_result = transforms
    lv = lv_str[::-1] if rev_lv else lv_str
    rv = rv_str[::-1] if rev_rv else rv_str
    a = parse(lv, bij)
    b = parse(rv, bij)
    try:
        result = op_func(a, b)
    except:
        return False
    if result is None: return False
    # Generate inv bij
    bij_inv = {v: k for k, v in bij.items()}
    # Try different target lengths
    target_len = len(result_str)
    # Encode result
    enc_str = encode(result, bij_inv, target_len)
    if enc_str is None:
        # Try without padding
        enc_str = encode(result, bij_inv, None)
        if enc_str is None: return False
    if rev_result: enc_str = enc_str[::-1]
    return enc_str == result_str

# Iterate over all 8-char-to-10-digit injections
from itertools import permutations
count = 0
valid_bijs = []
for digits in permutations(range(10), len(known_chars)):
    bij = dict(zip(known_chars, digits))
    # For each example, find at least one (op, transform) combination
    ok = True
    chosen = []
    for i, e in enumerate(ex):
        iv, ov = e['input_value'], e['output_value']
        lv_str, rv_str = iv[0:2], iv[3:5]
        found = False
        for op_name, op_func in OPS.items():
            for transforms in [(False, False, False), (False, False, True), (False, True, False), (False, True, True),
                                (True, False, False), (True, False, True), (True, True, False), (True, True, True)]:
                if try_op(op_func, lv_str, rv_str, ov, bij, transforms):
                    chosen.append((op_name, transforms))
                    found = True
                    break
            if found: break
        if not found:
            ok = False
            break
    if ok:
        count += 1
        valid_bijs.append((bij, chosen))
        if count <= 5:
            print('Bij:', bij, 'Chosen:', chosen)

print('Total valid bij:', count)
