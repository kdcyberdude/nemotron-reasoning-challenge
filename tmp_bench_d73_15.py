"""Find % solution compatible with : mul bij. Use sign char treatment for %."""
import json, sys
sys.path.insert(0, '/home/kd/Desktop/proj/kaggle/nemotron')
import crypto_brute_fast as F

p = json.loads(open('/home/kd/Desktop/proj/kaggle/nemotron/dataset/problems/d73ef5bf.jsonl').read())
ex = p['examples']

base_bij = {']': 7, '(': 0, "'": 8, '/': 3, '^': 4, '|': 6}
# Try each non-base char as sign char for %
pct_pairs = []
for e in ex:
    if e['input_value'][2] == '%':
        pct_pairs.append((e['input_value'][:2], e['input_value'][3:], e['output_value']))

# Sign chars to try
sign_candidates = ['\\', '$', ')', '?', None]
for sc in sign_candidates:
    sols = F.find_per_op_solutions(pct_pairs, sc, fixed_bij=base_bij, verbose=False)
    if sols:
        print(f'sign={sc!r}: {len(sols)} solutions')
        for s in sols[:5]:
            print(' ', s)

# Also try with all kinds of base bij subsets (allow some chars to be unfilled)
print('\nUnconstrained but with base_bij as filter constraint:')
# Just gen perms and filter against base_bij values
import itertools, numpy as np
chars_pct = sorted(set(c for lv,rv,res in pct_pairs for c in lv+rv+res))
print('chars_pct:', chars_pct)

# Brute manually with each op including sign-character logic
OPS_LIST = F._np_ops()
print(f'Ops to try: {len(OPS_LIST)}')

# Generate filtered perms
def gen_filtered(chars, fixed):
    fixed_in = {c:d for c,d in fixed.items() if c in chars}
    used = set(fixed.values())
    free_chars = [c for c in chars if c not in fixed_in]
    free_d = [d for d in range(10) if d not in used]
    if len(free_chars) > len(free_d): return []
    result = []
    for perm in itertools.permutations(free_d, len(free_chars)):
        bij = dict(fixed_in)
        for c,d in zip(free_chars, perm): bij[c]=d
        result.append(bij)
    return result

# For each sign char candidate (including non-sign), check each op/transform
for sc in ['\\', '$', ')', '?', None]:
    if sc is not None:
        # Body of res strips sign char
        check_pairs = []
        for lv,rv,res in pct_pairs:
            body = res[1:] if res.startswith(sc) else res
            check_pairs.append((lv, rv, body))
        # But we need to be sure all res actually start with sign char
        if not all(res.startswith(sc) for _,_,res in pct_pairs):
            continue
    else:
        check_pairs = pct_pairs
    chars_use = sorted(set(c for lv,rv,res in check_pairs for c in lv+rv+res))
    bijs = gen_filtered(chars_use, base_bij)
    if not bijs: continue
    for opname, opfn in OPS_LIST:
        for rl in (False,True):
            for rr in (False,True):
                for rres in (False,True):
                    for bij in bijs:
                        # apply transform
                        ok = True
                        for lv,rv,res in check_pairs:
                            LV = lv[::-1] if rl else lv
                            RV = rv[::-1] if rr else rv
                            RES = res[::-1] if rres else res
                            try:
                                a = int(''.join(str(bij[c]) for c in LV))
                                b = int(''.join(str(bij[c]) for c in RV))
                                exp = int(''.join(str(bij[c]) for c in RES))
                            except: ok=False; break
                            try: v = opfn(np.array([a]), np.array([b]))[0]
                            except: ok=False; break
                            if v == exp or (v >=0 and str(int(v)).zfill(len(RES))==''.join(str(bij[c]) for c in RES)):
                                pass
                            else:
                                ok = False; break
                        if ok:
                            extra = {k:v for k,v in bij.items() if k not in base_bij}
                            print(f'sign={sc!r} op={opname} rl={rl} rr={rr} rres={rres} extra={extra}')
