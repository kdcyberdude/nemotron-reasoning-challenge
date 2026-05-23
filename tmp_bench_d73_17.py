"""For % examples with base_bij known, enumerate all values of unknowns and
check what *result* the bij gives. Then we can deduce what op produces those numbers."""
import json, itertools

p = json.loads(open('/home/kd/Desktop/proj/kaggle/nemotron/dataset/problems/d73ef5bf.jsonl').read())
ex = p['examples']

base_bij = {']': 7, '(': 0, "'": 8, '/': 3, '^': 4, '|': 6}
# 4 unknowns: $, ), \\, ?  -> from {1, 2, 5, 9}
unknowns = ['$', ')', '\\', '?']
free = [1, 2, 5, 9]

# Enumerate
print(f'{"$":^4} {")":^4} {"\\\\":^4} {"?":^4} | ex1 (a=70 b=?1) -> 1|$ ; ex2 (a=)? b=63) -> 1$3')
for assign in itertools.permutations(free, 4):
    bij = dict(base_bij)
    for c,d in zip(unknowns, assign): bij[c] = d
    a1 = bij[']']*10 + bij['(']  # 70
    b1 = bij['?']*10 + bij['\\']
    r1 = bij['\\']*100 + bij['|']*10 + bij['$']
    a2 = bij[')']*10 + bij['?']
    b2 = bij['|']*10 + bij['/']  # 63
    r2 = bij['\\']*100 + bij['$']*10 + bij['/']
    print(f'{assign[0]:^4} {assign[1]:^4} {assign[2]:^4} {assign[3]:^4} | {a1} % {b1} = {r1}; {a2} % {b2} = {r2}')
