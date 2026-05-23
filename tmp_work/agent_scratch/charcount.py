import json
p = json.loads(open('dataset/problems/76587d66.jsonl').read())
by_op = {}
for e in p['examples']:
    iv = e['input_value']
    for i, c in enumerate(iv):
        if c in '+-*/' and 0 < i < len(iv)-1:
            op = c
            l, r = iv[:i], iv[i+1:]
            by_op.setdefault(op, []).append((l, r, e['output_value']))
            break
for op, pairs in by_op.items():
    chars = set(c for l,r,o in pairs for c in l+r+o)
    print(f'op={op!r} chars={chars} #={len(chars)} pairs={pairs}')
