import json
p = json.loads(open('dataset/problems/76587d66.jsonl').read())
print('Q:', repr(p['question']))
print('A:', repr(p['answer']))
for e in p['examples']:
    print(repr(e['input_value']), '->', repr(e['output_value']))

# Apply the bijection found:
bij = {'%': 6, '(': 9, '/': 4, '>': 0, ']': 1, '^': 5, '@': 7, '`': 8}
# cfg for '*': add, for '-': cross_mul

# Each example must be parsed as lhs op rhs
print()
print('Parsing:')
for e in [(p['question'], p['answer'])] + [(ex['input_value'], ex['output_value']) for ex in p['examples']]:
    iv, ov = e
    print(f'input={iv!r} output={ov!r}')
    # Find op character (+, -, *, etc.)
    for op in '+-*/':
        if op in iv:
            l, r = iv.split(op)
            print(f'  op={op} l={l!r} r={r!r}')
            lv = ''.join(str(bij.get(c,'?')) for c in l)
            rv = ''.join(str(bij.get(c,'?')) for c in r)
            ov_v = ''.join(str(bij.get(c,'?')) for c in ov)
            print(f'  lv={lv} rv={rv} ov={ov_v}')
            try:
                lv_i = int(lv)
                rv_i = int(rv)
                ov_i = int(ov_v) if ov_v else 0
                print(f'  l+r={lv_i + rv_i}, l-r={lv_i - rv_i}, l*r={lv_i * rv_i}')
                # cross_mul: (a//10)*(b//10)+(a%10)*(b%10) — but l/r are short
                # Let's pad them appropriately
                # cross_mul of single digits = 0*0 + l*r = l*r
                if lv_i < 10 and rv_i < 10:
                    cm = 0 * 0 + lv_i * rv_i
                else:
                    cm = (lv_i//10) * (rv_i//10) + (lv_i%10) * (rv_i%10)
                print(f'  cross_mul={cm}')
            except:
                pass
            break
