"""Verify the chosen bijection + ops solve all examples."""
import json
p = json.loads(open('dataset/problems/cc92d89f.jsonl').read())

letters = sorted({c for e in p['examples'] for c in e['input_value']+e['output_value']} | set(p['question']+p['answer']))
letters = [c for c in letters if c not in '+-*']

bij = {'"': 2, '(': 4, ')': 5, '>': 0, '?': 7, '[': 1, '^': 9, '`': 8, '|': 3, '}': 6}
# op map for input op chars '-', '+', '*'
# Ex1 op '-' = '-'  (a-b = 0 when a==b, fits)
# Ex2 op '+' = 'concat_ab'
# Ex3 op '-' = '-'  (a-b)
# Ex4 op '*' = '*+1'
# Question op '-' = '-'

# But Ex1 and Ex3 share input char '-' both mapped to '-'. Good.
# So mapping is: '-' -> '-', '+' -> 'concat_ab', '*' -> '*+1'

# Verify all examples:
import operator
def parse_num(s):
    return int(''.join(str(bij[c]) for c in s))

inv = {v:k for k,v in bij.items()}

def fmt(r):
    if r < 0:
        s = str(-r)
        return '-' + ''.join(inv[int(d)] for d in s)
    s = str(r)
    return ''.join(inv[int(d)] for d in s)

opmap = {'-': lambda a,b: a-b, '+': lambda a,b: a*100+b, '*': lambda a,b: a*b+1}

for e in p['examples']:
    iv = e['input_value']
    ov = e['output_value']
    a = parse_num(iv[:2])
    b = parse_num(iv[3:])
    op = iv[2]
    r = opmap[op](a,b)
    got = fmt(r)
    print(f'{iv} -> {got} (expected {ov}): {"OK" if got==ov else "FAIL"}')

# Question
q = p['question']
a = parse_num(q[:2])
b = parse_num(q[3:])
op = q[2]
r = opmap[op](a,b)
print(f'Q {q} -> {fmt(r)} (gold {p["answer"]})')
