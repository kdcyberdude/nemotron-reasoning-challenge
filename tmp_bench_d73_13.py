"""Constrain % with known : bij and find solutions."""
import json, sys
sys.path.insert(0, '/home/kd/Desktop/proj/kaggle/nemotron')

import crypto_brute_fast as F

p = json.loads(open('/home/kd/Desktop/proj/kaggle/nemotron/dataset/problems/d73ef5bf.jsonl').read())
ex = p['examples']

# pairs for %
pct_pairs = []
for e in ex:
    if e['input_value'][2] == '%':
        lv = e['input_value'][:2]
        rv = e['input_value'][3:]
        res = e['output_value']
        pct_pairs.append((lv, rv, res))

print('% pairs:', pct_pairs)
# Known bij from :
fixed_bij = {']': 7, '(': 0, "'": 8, '/': 3, '^': 4, '|': 6}

# Try with no sign char first
print('\n--- No sign char, fixed bij ---')
sols = F.find_per_op_solutions(pct_pairs, None, fixed_bij=fixed_bij, verbose=True)
print(f'{len(sols)} solutions')
for s in sols[:10]:
    print(' ', s)

# Try with sign chars = various unknowns
print('\n--- Sign char "\\\\" ---')
sols = F.find_per_op_solutions(pct_pairs, '\\', fixed_bij=fixed_bij, verbose=True)
print(f'{len(sols)} solutions')
for s in sols[:10]:
    print(' ', s)

# Try with no fixed bij and no sign
print('\n--- No fixed bij, no sign ---')
sols = F.find_per_op_solutions(pct_pairs, None, fixed_bij=None, verbose=False)
print(f'{len(sols)} solutions')
for s in sols[:20]:
    print(' ', s)
