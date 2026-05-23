import json, itertools, collections
from itertools import permutations

p = json.loads(open('/home/kd/Desktop/proj/kaggle/nemotron/dataset/problems/f7828fc1.jsonl').read())

# Position 2 = operator
# left 2-digit, right 2-digit, output some str
# Output chars come from same set => same bijection
# Let's collect all non-operator chars (letters) and operators
LETTERS = set()
OPS = set()
for e in p['examples']:
    iv = e['input_value']
    for i,c in enumerate(iv):
        if i == 2:
            OPS.add(c)
        else:
            LETTERS.add(c)
    for c in e['output_value']:
        LETTERS.add(c)

iv = p['question']
for i,c in enumerate(iv):
    if i == 2:
        OPS.add(c)
    else:
        LETTERS.add(c)
print('LETTERS:', sorted(LETTERS), 'n=', len(LETTERS))
print('OPS:', sorted(OPS))

# Now try all bijections (letters -> digits 0-9)
# 10 letters? Let's see
# 10 letters - so just try all 10! = 3.6M perms. Maybe too slow. Let's first try with operator semantics
LETTERS = sorted(LETTERS)
print('count:', len(LETTERS))

def to_num(s, m):
    n = 0
    for c in s:
        n = n*10 + m[c]
    return n

OP_FNS = {
    '+': lambda a,b: a+b,
    '-': lambda a,b: a-b,
    '*': lambda a,b: a*b,
    '/': lambda a,b: a//b if b!=0 else None,
}

# Build constraint: for each example, output_value as digits = op(left,right)
# Also need leading zero rules? Let's not worry, may need to figure out
examples = p['examples']
import time
t0 = time.time()
count = 0
found = []
for perm in permutations(range(10), len(LETTERS)):
    m = dict(zip(LETTERS, perm))
    ok = True
    for e in examples:
        iv = e['input_value']
        ov = e['output_value']
        op = iv[2]
        left = iv[:2]
        right = iv[3:]
        # leading zero check? Skip if either has leading 0 - check later
        try:
            a = to_num(left, m)
            b = to_num(right, m)
            out = to_num(ov, m)
        except:
            ok = False; break
        f = OP_FNS.get(op)
        if f is None:
            ok = False; break
        r = f(a, b)
        if r is None or r != out:
            ok = False; break
    if ok:
        found.append(m)
        if len(found) <= 5:
            print('FOUND:', m)
    count += 1
    if count % 500000 == 0:
        print(count, 'time:', time.time()-t0)
print('Total found:', len(found))
print('Time:', time.time()-t0)
