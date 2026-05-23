"""Smarter analysis: deduce ex2 op first using known structure ^[ + `[ = ^[`[."""
import json
import itertools

p = json.loads(open('dataset/problems/cc92d89f.jsonl').read())

letters = sorted({c for e in p['examples'] for c in e['input_value']+e['output_value']} | set(p['question']+p['answer']))
letters = [c for c in letters if c not in '+-*']

# Ex2: ^[ + `[ = ^[`[
# (10a+b) op (10c+b) = 1000a + 100b + 10c + b
# Let's check which op makes this identity hold for all valid a,b,c.
# RHS = 1000a+100b+10c+b = 1000a+101b+10c
# Test concat_ab: a*100+b where a=^[=10a+b, b=`[=10c+b. So (10a+b)*100+(10c+b) = 1000a+100b+10c+b = 1000a+101b+10c. YES! identity.
# So op2 must be concat_ab (with a=LHS, b=RHS).

# Ex3: [[ - (} = -|)
# (10a+a) op (10c+d) = -(10|*1+|*1 hmm)
# Let X=[, Y=(, Z=}. Output is -|).
# So abs(result) is a 2-digit number with digits | then ).
# (11X) op (10Y+Z) = -(10*|val + )val)
# Whatever op, this is one numeric equation.

# Ex4: ?" * ([ = "^)|
# Let P=?, Q=", Y=(, X=[. Output digits = ", ^, ), |.
# (10P+Q) op (10Y+X) = 1000*Q + 100*^val + 10*)val + |val.

# Ex1: ^( - ^( = >. With ANY symmetric op: a-a=0, b-a=0, b%a=0, (a-b)^2=0, b//a=1
# So output value is one of {0, 1} based on op.

# So op2 = concat_ab.
# Now let's search bijections more efficiently using just ex2 + ex1.
def parse_num(s, bij):
    return int(''.join(str(bij[c]) for c in s))

def apply_op(opname, a, b):
    if opname == '+': return a+b
    if opname == '-': return a-b
    if opname == '*': return a*b
    if opname == '+1': return a+b+1
    if opname == '-1': return a+b-1
    if opname == '*+1': return a*b+1
    if opname == '*-1': return a*b-1
    if opname == '*+a': return a*b+a
    if opname == '*+b': return a*b+b
    if opname == '*-a': return a*b-a
    if opname == '*-b': return a*b-b
    if opname == 'a2+b': return a*a+b
    if opname == 'b2+a': return b*b+a
    if opname == 'a2-b': return a*a-b
    if opname == 'b2-a': return b*b-a
    if opname == '(a+b)2': return (a+b)**2
    if opname == '(a-b)2': return (a-b)**2
    if opname == 'b-a': return b-a
    if opname == 'b//a':
        if a == 0: return None
        return b//a
    if opname == 'b%a':
        if a == 0: return None
        return b%a
    if opname == 'concat_ab': return a*100+b
    if opname == 'concat_ba': return b*100+a
    return None

def fmt(r, perm):
    if r < 0:
        digits = str(-r)
        return '-' + ''.join(letters[perm.index(int(d))] for d in digits)
    digits = str(r)
    return ''.join(letters[perm.index(int(d))] for d in digits)

# Use ex2 to constrain: it's an identity for ALL bijections IF op is concat_ab.
# So we need other examples to pin down the bijection.

# Use ex1 to constrain > value. Try op1 in possible symmetric.
# Use ex3 and ex4 to pin down rest.

# Total perms 10! = 3.6M. Should be fine for ~few seconds with filtering.

import time
t0 = time.time()
op2 = 'concat_ab'
ops1_cands = ['-', 'b-a', '(a-b)2', 'b%a', 'b//a']
ops3_cands = ['-', 'b-a', '*-1', '*-a', '*-b', 'a2-b', 'b2-a', '(a-b)2', 'b//a', 'b%a', '-1', '+1', '*+a', '*+b', '+', '*', '*+1']
ops4_cands = ['*', '*+1', '*-1', '*+a','*+b','*-a','*-b', 'a2+b', 'b2+a', '(a+b)2', 'concat_ab', 'concat_ba', '+']

solutions = []
for perm in itertools.permutations(range(10)):
    bij = dict(zip(letters, perm))
    # Ex1: same operand
    e1 = p['examples'][0]
    a1 = parse_num(e1['input_value'][:2], bij)
    b1 = parse_num(e1['input_value'][3:], bij)
    # Find op1 that matches
    matched_ops1 = []
    for op in ops1_cands:
        r = apply_op(op, a1, b1)
        if r is None: continue
        if fmt(r, perm) == e1['output_value']:
            matched_ops1.append(op)
    if not matched_ops1: continue

    # Ex2: concat_ab (identity)
    e2 = p['examples'][1]
    a2 = parse_num(e2['input_value'][:2], bij)
    b2 = parse_num(e2['input_value'][3:], bij)
    r2 = apply_op('concat_ab', a2, b2)
    if fmt(r2, perm) != e2['output_value']: continue

    # Ex3
    e3 = p['examples'][2]
    a3 = parse_num(e3['input_value'][:2], bij)
    b3 = parse_num(e3['input_value'][3:], bij)
    matched_ops3 = []
    for op in ops3_cands:
        r = apply_op(op, a3, b3)
        if r is None: continue
        if fmt(r, perm) == e3['output_value']:
            matched_ops3.append(op)
    if not matched_ops3: continue

    # Ex4
    e4 = p['examples'][3]
    a4 = parse_num(e4['input_value'][:2], bij)
    b4 = parse_num(e4['input_value'][3:], bij)
    matched_ops4 = []
    for op in ops4_cands:
        r = apply_op(op, a4, b4)
        if r is None: continue
        if fmt(r, perm) == e4['output_value']:
            matched_ops4.append(op)
    if not matched_ops4: continue

    solutions.append((bij, matched_ops1, matched_ops3, matched_ops4))
    if len(solutions) < 20:
        print(bij, matched_ops1, matched_ops3, matched_ops4)
print(f'Time: {time.time()-t0:.1f}s, solutions: {len(solutions)}')
