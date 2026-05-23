"""Analyze cc92d89f cryptarithm v2 — try novel ops per example."""
import json
import itertools

p = json.loads(open('dataset/problems/cc92d89f.jsonl').read())
print('Q:', p['question'], 'A:', p['answer'])
for e in p['examples']:
    print(repr(e['input_value']), '->', repr(e['output_value']))

letters = sorted({c for e in p['examples'] for c in e['input_value']+e['output_value']} | set(p['question']+p['answer']))
letters = [c for c in letters if c not in '+-*']
print('letters:', letters, 'n=', len(letters))

ops_for_plus = ['+', '+1', '-1', 'concat_ab', 'concat_ba', '(a+b)2', '*+a', '*+b', 'a2+b', 'b2+a', '*+1', '*']
ops_for_minus = ['-', '-1', 'b-a', '*-1', '*-a', '*-b', 'a2-b', 'b2-a', '(a-b)2', 'b//a', 'b%a', '+', '*', '+1']
ops_for_mul   = ['*', '*+1', '*-1', '*+a', '*+b', '*-a', '*-b', 'a2+b', 'b2+a', '(a+b)2', 'concat_ab', 'concat_ba', '+']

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

def parse_num(s, bij):
    return int(''.join(str(bij[c]) for c in s))

def fmt(r, perm):
    if r < 0:
        digits = str(-r)
        return '-' + ''.join(letters[perm.index(int(d))] for d in digits)
    digits = str(r)
    return ''.join(letters[perm.index(int(d))] for d in digits)

# Find candidate ops per example. > = 0 (from ex1)
# Find candidate ops in isolation by trying many bijections
# Approach: for each example, build constraints
# Example structure: iv = LHS(2) + OPCHAR + RHS(2), ov is result
# Use full brute over bijections to find ALL configurations

# Since we have a hint that ex2 is concat_ab, let's verify with ex1 == 0 type op
# Ex1: ^( - ^( = >. With concat_ab: a*100+a = > (1 digit). Impossible unless a=0 (but ^( bijection a!=0 maybe)
# So ex1 op must produce 0 single digit. Candidates: a-b (when a==b), b-a (same), (a-b)2, b%a (when a==b, b%a=0)
# Actually since a==b: a-b=0, b-a=0, (a-b)^2=0, b%a=0, b//a=1 (digit 1).
# So if >=0, op1 in {-, b-a, (a-b)2, b%a}.
# If >=1, op1 could be b//a.

# Let's not commit > value, just constrain that ex1 gives single digit.

ops1 = ['-', 'b-a', '(a-b)2', 'b%a', 'b//a', '*-1','*+1','-1','+1','*+a','*+b','*-a','*-b','+','*','a2-b','b2-a']
# ex2 op is concat_ab (likely)
# But let's try all reasonable ops giving 4-digit result
# For confirmation, the input '+' could mean concat_ab/concat_ba/multiply/(a+b)2
# Let's try: for each candidate (op1, op2, op3, op4), search bijections

import time
t0 = time.time()
solutions = []
# Limit op2 search
for op2 in ['concat_ab', 'concat_ba', '(a+b)2', '*+a', '*+b', '+', '*']:
    for op4 in ['concat_ab', 'concat_ba', '*+a','*+b','*+1','*-1','*-a','*-b','*','(a+b)2','a2+b','b2+a']:
        # Try every bijection
        for perm in itertools.permutations(range(10)):
            bij = dict(zip(letters, perm))
            # Ex2 check
            e2 = p['examples'][1]
            a2 = parse_num(e2['input_value'][:2], bij)
            b2 = parse_num(e2['input_value'][3:], bij)
            r2 = apply_op(op2, a2, b2)
            if r2 is None: continue
            if fmt(r2, perm) != e2['output_value']: continue
            # Ex4
            e4 = p['examples'][3]
            a4 = parse_num(e4['input_value'][:2], bij)
            b4 = parse_num(e4['input_value'][3:], bij)
            r4 = apply_op(op4, a4, b4)
            if r4 is None: continue
            if fmt(r4, perm) != e4['output_value']: continue
            # Now find op1, op3 that work
            for op1 in ops1:
                e1 = p['examples'][0]
                a1 = parse_num(e1['input_value'][:2], bij)
                b1 = parse_num(e1['input_value'][3:], bij)
                r1 = apply_op(op1, a1, b1)
                if r1 is None: continue
                if fmt(r1, perm) != e1['output_value']: continue
                for op3 in ['-', 'b-a', '*-1', '*-a', '*-b', 'a2-b', 'b2-a', '(a-b)2', 'b//a', 'b%a', '-1', '+1', '*+a', '*+b', '+', '*']:
                    e3 = p['examples'][2]
                    a3 = parse_num(e3['input_value'][:2], bij)
                    b3 = parse_num(e3['input_value'][3:], bij)
                    r3 = apply_op(op3, a3, b3)
                    if r3 is None: continue
                    if fmt(r3, perm) != e3['output_value']: continue
                    solutions.append((bij, op1, op2, op3, op4))
        if solutions:
            print(f'op2={op2} op4={op4}: {len(solutions)} solutions')
print(f'Time: {time.time()-t0:.1f}s')
print('Total:', len(solutions))
for s in solutions[:5]:
    print(s)
