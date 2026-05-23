import json
p = json.loads(open('dataset/problems/76587d66.jsonl').read())

bij = {'%': 6, '(': 9, '/': 4, '>': 0, ']': 1, '^': 5, '@': 7, '`': 8}
# For '*': transform=(False,False,False), op='add'
# For '-': transform=(False,False,True), op='cross_mul'
# Transform = (reverse_lhs, reverse_rhs, reverse_result)

def encode(s):
    return ''.join(str(bij[c]) for c in s)

def decode_num_to_chars(n, length, bij_inv):
    s = str(n).zfill(length)
    return ''.join(bij_inv[int(d)] for d in s)

bij_inv = {v:k for k,v in bij.items()}

# Check each example
for e in [(p['question'], p['answer'])] + [(ex['input_value'], ex['output_value']) for ex in p['examples']]:
    iv, ov = e
    print(f'\ninput={iv!r} output={ov!r}')
    for op_chr in '+-*/':
        if op_chr in iv:
            l, r = iv.split(op_chr)
            lv = int(encode(l))
            rv = int(encode(r))
            print(f'  op={op_chr} l={l} ({lv}) r={r} ({rv})')
            # Compute potential ops
            print(f'    l+r={lv+rv}, l-r={lv-rv}, l*r={lv*rv}')
            cm = (lv//10)*(rv//10)+(lv%10)*(rv%10)
            print(f'    cross_mul={cm}')
            ov_v = int(encode(ov)) if ov else 0
            print(f'    expected ov={ov} encoded={ov_v}')
            # try reverse_result for cross_mul on -
            if op_chr == '-':
                # cfg = (False, False, True) => rres=True
                # expected_val = digits in reverse order
                rlen = len(ov)
                ov_rev_str = ov[::-1]
                ov_rev_v = int(encode(ov_rev_str)) if ov else 0
                print(f'    reversed expected ov_rev={ov_rev_str} value={ov_rev_v}, cross_mul={cm}')
            if op_chr == '*':
                # cfg = (False, False, False), op='add'
                print(f'    add={lv+rv} expected={ov_v}')
            break
