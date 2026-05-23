"""Given the (a,b,r) tuples for both % examples, find which operation explains them."""

# 24 rows from previous analysis, but each row is one assignment
rows = [
    # ($, ), \\, ?), (a1, b1, r1, a2, b2, r2)
    ((1,2,5,9), (70,95,561, 29,63,513)),
    ((1,2,9,5), (70,59,961, 25,63,913)),
    ((1,5,2,9), (70,92,261, 59,63,213)),
    ((1,5,9,2), (70,29,961, 52,63,913)),
    ((1,9,2,5), (70,52,261, 95,63,213)),
    ((1,9,5,2), (70,25,561, 92,63,513)),
    ((2,1,5,9), (70,95,562, 19,63,523)),
    ((2,1,9,5), (70,59,962, 15,63,923)),
    ((2,5,1,9), (70,91,162, 59,63,123)),
    ((2,5,9,1), (70,19,962, 51,63,923)),
    ((2,9,1,5), (70,51,162, 95,63,123)),
    ((2,9,5,1), (70,15,562, 91,63,523)),
    ((5,1,2,9), (70,92,265, 19,63,253)),
    ((5,1,9,2), (70,29,965, 12,63,953)),
    ((5,2,1,9), (70,91,165, 29,63,153)),
    ((5,2,9,1), (70,19,965, 21,63,953)),
    ((5,9,1,2), (70,21,165, 92,63,153)),
    ((5,9,2,1), (70,12,265, 91,63,253)),
    ((9,1,2,5), (70,52,269, 15,63,293)),
    ((9,1,5,2), (70,25,569, 12,63,593)),
    ((9,2,1,5), (70,51,169, 25,63,193)),
    ((9,2,5,1), (70,15,569, 21,63,593)),
    ((9,5,1,2), (70,21,169, 52,63,193)),
    ((9,5,2,1), (70,12,269, 51,63,293)),
]

# For each row, find binary ops f(a,b) = r
ops = [
    ('a+b', lambda a,b: a+b),
    ('a-b', lambda a,b: a-b),
    ('b-a', lambda a,b: b-a),
    ('a*b', lambda a,b: a*b),
    ('a%b', lambda a,b: a%b if b else None),
    ('b%a', lambda a,b: b%a if a else None),
    ('a//b', lambda a,b: a//b if b else None),
    ('b//a', lambda a,b: b//a if a else None),
    ('abs(a-b)', lambda a,b: abs(a-b)),
    ('a*b%1000', lambda a,b: (a*b)%1000),
    ('a*b%100', lambda a,b: (a*b)%100),
    ('a*b-10', lambda a,b: a*b-10),
    ('a*b-100', lambda a,b: a*b-100),
    ('a*b-1000', lambda a,b: a*b-1000),
    ('a*b//10', lambda a,b: (a*b)//10),
    ('a*b//100', lambda a,b: (a*b)//100),
    ('a+b**2', lambda a,b: a+b*b),
    ('a**2+b', lambda a,b: a*a+b),
    ('a**2+b**2', lambda a,b: a*a+b*b),
    ('(a+b)**2', lambda a,b: (a+b)**2),
    ('(a+b)*10', lambda a,b: (a+b)*10),
    ('(a-b)**2', lambda a,b: (a-b)**2),
    ('a*b+a', lambda a,b: a*b+a),
    ('a*b+b', lambda a,b: a*b+b),
    ('a*b-a', lambda a,b: a*b-a),
    ('a*b-b', lambda a,b: a*b-b),
    ('a*b+a+b', lambda a,b: a*b+a+b),
    ('a*b-a-b', lambda a,b: a*b-a-b),
    ('a*10+b', lambda a,b: a*10+b),
    ('b*10+a', lambda a,b: b*10+a),
    ('a*100+b', lambda a,b: a*100+b),
    ('b*100+a', lambda a,b: b*100+a),
    ('a*b%10', lambda a,b: (a*b)%10),
    ('abs(a-b)*10', lambda a,b: abs(a-b)*10),
    ('a XOR b', lambda a,b: a^b),
    ('(a+b)//2', lambda a,b: (a+b)//2),
    ('a OR b', lambda a,b: a|b),
    ('a AND b', lambda a,b: a&b),
    ('a*2+b', lambda a,b: a*2+b),
    ('a+b*2', lambda a,b: a+2*b),
    ('a*b%101', lambda a,b: (a*b)%101),
    ('a*b%200', lambda a,b: (a*b)%200),
    ('a*b%150', lambda a,b: (a*b)%150),
    ('a*b%999', lambda a,b: (a*b)%999),
    ('a*b%512', lambda a,b: (a*b)%512),
    ('a*b mod 256', lambda a,b: (a*b)%256),
    ('a + b*7', lambda a,b: a + b*7),
    ('a * 7', lambda a,b: a * 7),
    ('a * 8', lambda a,b: a * 8),
    ('a + b + 100', lambda a,b: a+b+100),
    ('a*7+a*b', lambda a,b: a*7+a*b),
    # Cross-style
    ('a*(b%10)+b', lambda a,b: a*(b%10)+b),
    ('a*(b//10)+b', lambda a,b: a*(b//10)+b),
    ('a*(b%10)', lambda a,b: a*(b%10)),
    ('a*(b//10)', lambda a,b: a*(b//10)),
    ('(a%10)*b', lambda a,b: (a%10)*b),
    ('(a//10)*b', lambda a,b: (a//10)*b),
    # bit ops
    ('a<<1+b', lambda a,b: (a<<1)+b),
    ('a+(b<<1)', lambda a,b: a+(b<<1)),
    ('LV*RV+LV+RV', lambda a,b: a*b+a+b),
    ('a*b mod (10**3)', lambda a,b: (a*b)%(10**3)),
    ('(a+b)*7', lambda a,b: (a+b)*7),
    ('a*b//2', lambda a,b: (a*b)//2),
]

print('Testing each row...')
for assign, (a1,b1,r1,a2,b2,r2) in rows:
    for opname, opfn in ops:
        try:
            v1 = opfn(a1,b1); v2 = opfn(a2,b2)
            if v1 is None or v2 is None: continue
            if v1 == r1 and v2 == r2:
                print(f'  assign={assign} op={opname}: a={a1} b={b1} = {r1}; a={a2} b={b2} = {r2}')
        except: pass

# Also: maybe transform? Try with reversed LV/RV/RES per assignment
print('\nTrying with reversed transforms:')
import json
p = json.loads(open('/home/kd/Desktop/proj/kaggle/nemotron/dataset/problems/d73ef5bf.jsonl').read())
ex = p['examples']
base_bij = {']': 7, '(': 0, "'": 8, '/': 3, '^': 4, '|': 6}
unknowns = ['$', ')', '\\', '?']
free = [1, 2, 5, 9]
import itertools
exs_pct = [e for e in ex if e['input_value'][2]=='%']

for assign in itertools.permutations(free, 4):
    bij = dict(base_bij)
    for c,d in zip(unknowns, assign): bij[c]=d
    for rl in (False,True):
        for rr in (False,True):
            for rres in (False,True):
                cands = []
                for e in exs_pct:
                    lv,rv,res = e['input_value'][:2], e['input_value'][3:], e['output_value']
                    LV = lv[::-1] if rl else lv
                    RV = rv[::-1] if rr else rv
                    RES = res[::-1] if rres else res
                    try:
                        a = int(''.join(str(bij[c]) for c in LV))
                        b = int(''.join(str(bij[c]) for c in RV))
                        r = int(''.join(str(bij[c]) for c in RES))
                    except: cands=None; break
                    cands.append((a,b,r))
                if not cands: continue
                # check each op
                for opname, opfn in ops:
                    try:
                        ok = all(opfn(a,b)==r for a,b,r in cands)
                        if ok:
                            print(f'  assign={assign} rl={rl} rr={rr} rres={rres} op={opname}: {cands}')
                    except: pass
