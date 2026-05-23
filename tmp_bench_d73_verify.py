"""Verify our solution."""
import json
p = json.loads(open('/home/kd/Desktop/proj/kaggle/nemotron/dataset/problems/d73ef5bf.jsonl').read())

bij = {']': 7, '(': 0, "'": 8, '/': 3, '^': 4, '|': 6, '$': 2, ')': 5, '\\': 1, '?': 9}
inv_bij = {v: k for k, v in bij.items()}

def encode(n, length=None):
    s = str(n)
    if length: s = s.zfill(length)
    return ''.join(inv_bij[int(c)] for c in s)

def solve(lv_s, op, rv_s):
    lv = bij[lv_s[0]]*10 + bij[lv_s[1]]
    rv = bij[rv_s[0]]*10 + bij[rv_s[1]]
    if op == ':':
        v = lv * rv
    elif op == '*':
        v = lv - rv
    elif op == '%':
        v = lv + rv + 1
    return v

for e in p['examples']:
    inp = e['input_value']
    lv_s = inp[:2]; op = inp[2]; rv_s = inp[3:]
    v = solve(lv_s, op, rv_s)
    # encode with same number of chars as expected
    expected = e['output_value']
    s = str(v)
    pad_len = len(expected)
    if len(s) < pad_len: s = s.zfill(pad_len)
    encoded = ''.join(inv_bij[int(c)] for c in s)
    ok = encoded == expected
    print(f'{inp!r} -> v={v} encoded={encoded!r} expected={expected!r} {"OK" if ok else "FAIL"}')

# Question
q = p['question']
lv_s = q[:2]; op = q[2]; rv_s = q[3:]
v = solve(lv_s, op, rv_s)
# We don't know exact length, but try to infer
s = str(v)
encoded = ''.join(inv_bij[int(c)] for c in s)
print(f'\nQ {q!r} -> v={v} encoded={encoded!r} expected={p["answer"]!r}')
