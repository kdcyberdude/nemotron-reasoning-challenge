"""Find ALL configs (op, transform, bij) for : examples."""
import json, sys, itertools
sys.path.insert(0, '/home/kd/Desktop/proj/kaggle/nemotron')
import crypto_brute_fast as F

p = json.loads(open('/home/kd/Desktop/proj/kaggle/nemotron/dataset/problems/d73ef5bf.jsonl').read())
ex = p['examples']
colon_pairs = []
for e in ex:
    if e['input_value'][2] == ':':
        colon_pairs.append((e['input_value'][:2], e['input_value'][3:], e['output_value']))

print('Colon pairs:', colon_pairs)
# Unconstrained
sols = F.find_per_op_solutions(colon_pairs, None, fixed_bij=None, verbose=True)
print(f'\n{len(sols)} solutions, no sign')
for s in sols[:20]:
    print(' ', s)

# Try with sign char
for sc in ['/', "'", '(', '^', ']', '|']:
    if all(res.startswith(sc) for _,_,res in colon_pairs):
        sols = F.find_per_op_solutions(colon_pairs, sc, fixed_bij=None, verbose=False)
        print(f'\nsign={sc!r}: {len(sols)} solutions')
        for s in sols[:5]: print(' ', s)
