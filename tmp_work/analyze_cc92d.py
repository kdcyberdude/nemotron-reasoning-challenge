"""Check which of the candidate bijections gives the gold answer ')['."""
import json
import itertools

p = json.loads(open('dataset/problems/cc92d89f.jsonl').read())

letters = sorted({c for e in p['examples'] for c in e['input_value']+e['output_value']} | set(p['question']+p['answer']))
letters = [c for c in letters if c not in '+-*']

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

cands = [
    ({'"': 1, '(': 3, ')': 7, '>': 0, '?': 5, '[': 6, '^': 8, '`': 4, '|': 2, '}': 9}, '-', '(a-b)2', 'b%a', 'b-a', '*+b'),
    ({'"': 2, '(': 4, ')': 5, '>': 0, '?': 7, '[': 1, '^': 9, '`': 8, '|': 3, '}': 6}, '-', '-', '*+1'),
    ({'"': 2, '(': 4, ')': 8, '>': 0, '?': 6, '[': 1, '^': 5, '`': 7, '|': 3, '}': 9}, '-', '-', '*+b'),
    ({'"': 2, '(': 4, ')': 9, '>': 0, '?': 5, '[': 6, '^': 3, '`': 8, '|': 1, '}': 7}, '-', 'b-a', '*-1'),
    ({'"': 2, '(': 6, ')': 3, '>': 0, '?': 4, '[': 5, '^': 7, '`': 9, '|': 1, '}': 8}, '-', '-', '*+1'),
    ({'"': 3, '(': 0, ')': 7, '>': 1, '?': 6, '[': 5, '^': 9, '`': 2, '|': 4, '}': 8}, 'b//a', 'b-a', 'a2+b'),
    ({'"': 6, '(': 8, ')': 1, '>': 0, '?': 2, '[': 3, '^': 9, '`': 7, '|': 5, '}': 4}, '-', '-', 'b2+a'),
]

# Question: ?|-""  (gold )[)
q = p['question']
print('Q:', repr(q), 'lhs:', q[:2], 'rhs:', q[3:], 'op:', q[2])

# For each candidate, try all minus_cands operators
ops3_cands = ['-', 'b-a', '*-1', '*-a', '*-b', 'a2-b', 'b2-a', '(a-b)2', 'b//a', 'b%a', '-1', '+1', '*+a', '*+b', '+', '*', '*+1', 'concat_ab', 'concat_ba', '(a+b)2', 'a2+b', 'b2+a']

print()
for c in cands:
    bij = c[0]
    perm = tuple(bij[l] for l in letters)
    a = parse_num(q[:2], bij)
    b = parse_num(q[3:], bij)
    # The 3rd entry op (or 4th) is the minus operator deduced for ex3
    # Question uses '-' op like ex3
    # Try the deduced op3 (last in the tuple varies). Let's extract op3 from ex3.
    # In tuples above, the op for ex3 is the second-from-last for first one, etc. Let me re-check structure.
    # Actually I muddled. Tuple form: (bij, op1, ..., op3 or op4 depending)
    print('--- bij:', bij)
    for op in ops3_cands:
        r = apply_op(op, a, b)
        if r is None: continue
        s = fmt(r, perm)
        if s == ')[':
            print(f'  MATCH op={op}: {a}{op}{b}={r} -> {s}')
