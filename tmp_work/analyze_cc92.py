"""Analyze cc92d89f cryptarithm."""
import json
import itertools

p = json.loads(open('dataset/problems/cc92d89f.jsonl').read())
print('Q:', p['question'], 'A:', p['answer'])
for e in p['examples']:
    print(repr(e['input_value']), '->', repr(e['output_value']))

letters = sorted({c for e in p['examples'] for c in e['input_value']+e['output_value']} | set(p['question']+p['answer']))
letters = [c for c in letters if c not in '+-*']
print('letters:', letters, 'n=', len(letters))

# Try to find bijection where each example matches some op pattern
# Examples:
# ^( - ^( = > (length 1)  -> 0
# ^[ + `[ = ^[`[ (length 4)
# [[ - (} = -|) (length 3, with leading -)
# ?" * ([ = "^)| (length 4)

# Suspicion: maybe result is the numeric result rendered as decimal digits using bijection
# Ex1: any x - x = 0, render: '>' (1 digit). So > represents '0'.
# Ex3: [[ - (} = -|), render: 'absolute value as digits', with '-' prefix
# Ex2: ^[ + `[ = ^[`[ (4-digit result), so sum is large 4-digit number
# Ex4: ?" * ([ = "^)| (4-digit), product is 4-digit

# Let > -> 0
# Try all bijections
from itertools import permutations

results = []
ops = ['-', '+', '-', '*']  # the operator for examples 1..4

def parse_result(s, bij_back):
    # s is digit string, may have leading '-'
    if s.startswith('-'):
        return -int(''.join(bij_back[c] for c in s[1:]))
    return int(''.join(bij_back[c] for c in s))

def parse_num(s, bij):
    return int(''.join(str(bij[c]) for c in s))

# Try novel ops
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

# For each example, find which op gives result whose digits length matches output
# Ex1: output '>' = 1 char. a-a = 0 -> 1 digit. plausible for '-' giving 0
# Or anything else giving single digit.
# Ex2: ^[ + `[ = ^[`[ (4 chars).
# Ex3: [[ - (} = -|) (3 chars including '-' sign, so 2-digit number)
# Ex4: ?" * ([ = "^)| (4 chars)

# Try all op assignments for each example slot
plus_ops = ['+', '+1', '-1', 'concat_ab', 'concat_ba', '(a+b)2', '*+a', '*+b', 'a2+b', 'b2+a']
minus_ops = ['-', '-1', 'b-a', '*-1', '*-a', '*-b', 'a2-b', 'b2-a', '(a-b)2', 'b//a', 'b%a']
mul_ops = ['*', '*+1', '*-1', '*+a', '*+b', '*-a', '*-b', 'a2+b', 'b2+a', '(a+b)2', 'concat_ab', 'concat_ba']

# > = 0 forced from ex1
solutions = []

count = 0
for perm in itertools.permutations(range(10)):
    bij = dict(zip(letters, perm))
    if bij['>'] != 0:
        continue
    count += 1
    # For ex1: ^( OP ^( = >. With LHS=RHS, regular '-' gives 0. Also 'b-a' gives 0.
    # Also '*-a' = a*a-a = a*(a-1), needs to equal 0. So a=0 or a=1. ^( as 2-digit only =0 if both 0 (impossible, bijection).
    # '*-b' similar. '(a-b)2' = 0. b%a = 0 (when a divides b, here always when a=b).
    # 'b//a' = 1 when a=b.
    # Let's just try minus_ops on ex1
    for op1 in ['-', 'b-a', '(a-b)2', 'b%a']:
        for op2 in plus_ops:
            for op3 in minus_ops:
                for op4 in mul_ops:
                    ok = True
                    for e, opname in zip(p['examples'], [op1, op2, op3, op4]):
                        iv = e['input_value']
                        ov = e['output_value']
                        a = parse_num(iv[:2], bij)
                        b = parse_num(iv[3:], bij)
                        r = apply_op(opname, a, b)
                        if r is None: ok=False; break
                        if r < 0:
                            digits = str(-r)
                            expected = '-' + ''.join(letters[perm.index(int(d))] for d in digits)
                        else:
                            digits = str(r)
                            expected = ''.join(letters[perm.index(int(d))] for d in digits)
                        if expected != ov:
                            ok = False
                            break
                    if ok:
                        solutions.append((bij, op1,op2,op3,op4))
                        if len(solutions) < 5:
                            print('BIJ:', bij, 'ops:', op1, op2, op3, op4)

print('Total solutions:', len(solutions))
if solutions:
    bij = solutions[0]
    q = p['question']
    a = parse_num(q[:2], bij)
    b = parse_num(q[3:], bij)
    op = q[2]
    if op == '+': r = a+b
    elif op == '-': r = a-b
    elif op == '*': r = a*b
    print('Q computation:', a, op, b, '=', r)
    if r < 0:
        ans = '-' + ''.join(letters[list(bij.values()).index(int(d))] for d in str(-r))
    else:
        ans = ''.join(letters[list(bij.values()).index(int(d))] for d in str(r))
    print('Predicted ans:', ans, 'gold:', p['answer'])
