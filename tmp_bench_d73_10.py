"""Try wider variety of ops, including those using digit-level ops."""
import json, itertools

p = json.loads(open('/home/kd/Desktop/proj/kaggle/nemotron/dataset/problems/d73ef5bf.jsonl').read())

base_bij = {']': 7, '(': 0, "'": 8, '/': 3, '^': 4, '|': 6}
unknowns = ['$', ')', '\\', '?']
free = [1, 2, 5, 9]

# Per-digit operations: a is 2-digit (a0,a1), b is 2-digit (b0,b1)
# Treat a,b as 2-digit strings
def digit_ops(a, b):
    a0, a1 = a//10, a%10
    b0, b1 = b//10, b%10
    res = {
        'a0+b0': a0+b0,
        'a0+b1': a0+b1,
        'a1+b0': a1+b0,
        'a1+b1': a1+b1,
        'a0*b0': a0*b0,
        'a0*b1': a0*b1,
        'a1*b0': a1*b0,
        'a1*b1': a1*b1,
        'a0-b0': abs(a0-b0),
        'a0-b1': abs(a0-b1),
        'a1-b0': abs(a1-b0),
        'a1-b1': abs(a1-b1),
        'sum_all': a0+a1+b0+b1,
        'prod_all': a0*a1*b0*b1,
        'a0+a1': a0+a1,
        'b0+b1': b0+b1,
        'a0*a1': a0*a1,
        'b0*b1': b0*b1,
        'min_a_b': min(a, b),
        'max_a_b': max(a, b),
        'min_dig': min(a0, a1, b0, b1),
        'max_dig': max(a0, a1, b0, b1),
        'a0_concat_b0': a0*10+b0,
        'a0_concat_b1': a0*10+b1,
        'a1_concat_b0': a1*10+b0,
        'a1_concat_b1': a1*10+b1,
        'a0_concat_a1_concat_b0': a0*100+a1*10+b0,
        'a0_concat_a1_concat_b1': a0*100+a1*10+b1,
        'a0_concat_b0_concat_a1': a0*100+b0*10+a1,
        'b0_concat_a0_concat_a1': b0*100+a0*10+a1,
        '(a+b) mod 1000': (a+b)%1000,
        '(a-b) mod 100': (a-b)%100,
        '(a*b) shifted >>1': (a*b)>>1,
        '(a*b) shifted <<1': (a*b)<<1,
        'a*b + a*b//10': a*b + (a*b)//10,
        'lrot a*b': int(str(a*b)[1:] + str(a*b)[0]) if a*b>=10 else a*b,
        'rrot a*b': int(str(a*b)[-1] + str(a*b)[:-1]) if a*b>=10 else a*b,
        'a+b doubled': (a+b)*2,
        'a+b * 3': (a+b)*3,
        'a^b': a**b if b<10 else None,
        'b^a': b**a if a<10 else None,
        'a*b - a0*a1': a*b - a0*a1,
        'a*b + a0*a1': a*b + a0*a1,
        'a*b - b0*b1': a*b - b0*b1,
        'a*b + b0*b1': a*b + b0*b1,
        'a0**2 + a1**2': a0**2 + a1**2,
        'b0**2 + b1**2': b0**2 + b1**2,
        'a**2 mod 1000': (a**2)%1000,
        'b**2 mod 1000': (b**2)%1000,
        'a**2 - b**2': a*a - b*b if a >= b else None,
        'a**2 + b**2 sqrt-ish': a*a + b*b,
    }
    return res

ex = p['examples']
from collections import defaultdict
by_op = defaultdict(list)
for e in ex:
    by_op[e['input_value'][2]].append(e)
exs_pct = by_op['%']

def check_op(exs, op_results_dict, opname, rl, rr, rres, bij):
    """op_results_dict: per-call dict for each example."""
    res_pairs = []
    for e in exs:
        lv,rv,res = e['input_value'][:2], e['input_value'][3:], e['output_value']
        LV = lv[::-1] if rl else lv
        RV = rv[::-1] if rr else rv
        RES = res[::-1] if rres else res
        try:
            a = int(''.join(str(bij[c]) for c in LV))
            b = int(''.join(str(bij[c]) for c in RV))
            expected = int(''.join(str(bij[c]) for c in RES))
        except: return None
        dops = digit_ops(a, b)
        if opname not in dops: return None
        v = dops[opname]
        if v is None: return None
        # check value or zfill
        s = str(v)
        es = ''.join(str(bij[c]) for c in RES)
        if not (s == es or s.zfill(len(RES)) == es):
            return None
    return True

solutions = []
for assign in itertools.permutations(free, 4):
    bij = dict(base_bij)
    for c,d in zip(unknowns, assign): bij[c] = d
    # ensure : ok
    if not (88*83 == 7304):  # always true
        pass
    # for each op,
    all_ops = list(digit_ops(70, 21).keys())
    for opname in all_ops:
        for rl in (False,True):
            for rr in (False,True):
                for rres in (False,True):
                    ok = check_op(exs_pct, None, opname, rl, rr, rres, bij)
                    if ok:
                        print(f'bij={ {k:bij[k] for k in unknowns} } op={opname} rl={rl} rr={rr} rres={rres}')
                        solutions.append((dict(bij), opname, rl, rr, rres))

print(f'\\n{len(solutions)} solutions for %')
for s in solutions[:10]: print(' ', s)
