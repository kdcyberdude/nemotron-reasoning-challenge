"""Manual analysis: brute over plausible (op, bij) for ex1, check ex2 and ex3."""
import json
import math
from itertools import permutations

p = json.loads(open('/home/kd/Desktop/proj/kaggle/nemotron/dataset/problems/5e95a417.jsonl').read())
ex = p['examples']

# Known chars and ops
# ex1: || : ]? = ]$?&  (chars: |, ], ?, $, &)
# ex2: |? < {| = (|   (chars: |, ?, {, ()
# ex3: ?( ` &/ = ]]{  (chars: ?, (, &, /, ])
# Q: $] : ]$ = ??? (chars: $, ], ?)
# answer adds: ( and >

# For ex1 (op=':') = mul gives unique bij forced (with leading-zero pad to 4):
# Constraint: 11*a * (10b + c) = 1000b + 100d + 10c + e
# where a=|, b=], c=?, d=$, e=&
# Found: |=4, ?=3, $=1, &=2, ]=0
# But Q gives wrong answer with this.

# Alternative ops for ex1 with same bij:
def parse_num(s, bij):
    n = 0
    for c in s:
        if c not in bij: return None
        n = n*10 + bij[c]
    return n

def encode(n, bij_inv, target_len=None):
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
        if 0 not in bij_inv: return None
        s = bij_inv[0] * (target_len - len(s)) + s
    return s

# Forced bij for ex1 with mul:
bij1 = {'|':4, ']':0, '?':3, '$':1, '&':2}

# Verify ex1 with op=':' = mul, no transform
a = parse_num('||', bij1); b = parse_num(']?', bij1)
print('Ex1: 44 * 03 =', a*b, '-> 0132')
bij_inv1 = {v:k for k,v in bij1.items()}
print('Encoded:', encode(a*b, bij_inv1, 4))

# Now ex2: |? < {| = (|
# |=4, ?=3 known. Need to find {, (
# Free digits: 5,6,7,8,9
# ex2: 43 op (10x + 4) = '(|' encoded as some number
# We don't know which op until we figure out ex2

# Let's iterate (, {
for c_dig in range(10):
    for cb_dig in range(10):
        if c_dig in bij1.values(): continue
        if cb_dig in bij1.values(): continue
        if c_dig == cb_dig: continue
        bij2 = dict(bij1); bij2['('] = c_dig; bij2['{'] = cb_dig
        bij_inv2 = {v:k for k,v in bij2.items()}
        a = parse_num('|?', bij2); b = parse_num('{|', bij2)
        target = '(|'
        for op_name, op_func in [
            ('add', lambda x,y: x+y),
            ('sub', lambda x,y: x-y),
            ('b-a', lambda x,y: y-x),
            ('mul', lambda x,y: x*y),
            ('absdiff', lambda x,y: abs(x-y)),
            ('avg_floor', lambda x,y: (x+y)//2),
            ('avg_ceil', lambda x,y: (x+y+1)//2),
            ('lcm', lambda x,y: (x*y)//math.gcd(x,y) if x and y else 0),
            ('gcd', lambda x,y: math.gcd(x,y)),
            ('dig_sum_ab', lambda x,y: (x//10)+(x%10)+(y//10)+(y%10)),
            ('dig_diff', lambda x,y: ((x//10)-(y//10))*10 + ((x%10)-(y%10))),
            ('mod', lambda x,y: x%y if y else None),
            ('floordiv', lambda x,y: x//y if y else None),
        ]:
            try:
                r = op_func(a, b)
                if r is None or r < 0: continue
                enc = encode(r, bij_inv2, len(target))
                if enc == target:
                    print(f'  Ex2 OK: (={c_dig} {{={cb_dig} op={op_name}: {a} op {b} = {r} -> {enc}')
                if enc and enc == target[::-1]:
                    print(f'  Ex2 OK_REV: (={c_dig} {{={cb_dig} op={op_name}: {a} op {b} = {r} -> {enc}')
            except: pass
