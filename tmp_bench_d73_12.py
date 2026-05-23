"""Don't constrain bij. Search broadly for % using bijection only over those chars in % examples."""
import json, itertools

p = json.loads(open('/home/kd/Desktop/proj/kaggle/nemotron/dataset/problems/d73ef5bf.jsonl').read())
ex = p['examples']
exs_pct = [e for e in ex if e['input_value'][2]=='%']

# % chars used
chars_pct = sorted(set(c for e in exs_pct for c in e['input_value']+e['output_value']) - {'%'})
print('chars in %', chars_pct, 'count:', len(chars_pct))
# expect: ], (, ?, \, /, $, |, ) = 8 chars

OPS = [
    ('a+b', lambda a,b: a+b),
    ('a-b', lambda a,b: a-b),
    ('b-a', lambda a,b: b-a),
    ('a*b', lambda a,b: a*b),
    ('a%b', lambda a,b: a%b if b else None),
    ('b%a', lambda a,b: b%a if a else None),
    ('a//b', lambda a,b: a//b if b else None),
    ('b//a', lambda a,b: b//a if a else None),
    ('abs(a-b)', lambda a,b: abs(a-b)),
    ('a*b mod 1000', lambda a,b: (a*b)%1000),
    ('a*b mod 100', lambda a,b: (a*b)%100),
    ('a*b - 10', lambda a,b: a*b-10),
    ('a*b - 100', lambda a,b: a*b-100),
    ('a*b - 1000', lambda a,b: a*b-1000),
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
    ('a*b mod 10', lambda a,b: (a*b)%10),
    ('abs(a-b)*10', lambda a,b: abs(a-b)*10),
    ('a XOR b', lambda a,b: a^b),
    ('(a+b)//2', lambda a,b: (a+b)//2),
    ('a OR b', lambda a,b: a|b),
    ('a AND b', lambda a,b: a&b),
    ('a*2+b', lambda a,b: a*2+b),
    ('a+b*2', lambda a,b: a+2*b),
    ('a*3', lambda a,b: 3*a),
    ('b*3', lambda a,b: 3*b),
    ('a*b mod 200', lambda a,b: (a*b)%200),
    ('a*b%150', lambda a,b: (a*b)%150),
    ('a+b+10', lambda a,b: a+b+10),
    ('a+b+100', lambda a,b: a+b+100),
    ('a+b-10', lambda a,b: a+b-10),
    ('a+b+a*b', lambda a,b: a+b+a*b),
    ('(a%b)+b', lambda a,b: (a%b)+b if b else None),
    ('(a//b)+b', lambda a,b: (a//b)+b if b else None),
    ('a-b**2', lambda a,b: a-b*b),
    ('a-(b%10)', lambda a,b: a - (b%10)),
    ('a + (b%10)*10', lambda a,b: a + (b%10)*10),
    ('a*10', lambda a,b: a*10),
    ('b*10', lambda a,b: b*10),
    ('reverse of a*b', lambda a,b: int(str(a*b)[::-1])),
    ('reverse of a+b', lambda a,b: int(str(a+b)[::-1])),
    ('reverse of abs(a-b)', lambda a,b: int(str(abs(a-b))[::-1])),
    ('a*b + b*100', lambda a,b: a*b + b*100),
    ('a*b + a*100', lambda a,b: a*b + a*100),
    ('a*b + 100', lambda a,b: a*b + 100),
    ('a*b - 50', lambda a,b: a*b - 50),
    ('a*b + 200', lambda a,b: a*b + 200),
    ('a*b - 1700', lambda a,b: a*b - 1700),
    # Concatenation-style
    ('a as 2-dig + b as 2-dig (4-dig)', lambda a,b: a*100+b),
    # The result might be 'a-b' but padded to 3
    # Try a-b*10 etc
    ('a + b%10', lambda a,b: a + (b%10)),
    ('a - b%10', lambda a,b: a - (b%10)),
    ('a + b//10', lambda a,b: a + (b//10)),
    ('a - b//10', lambda a,b: a - (b//10)),
    ('a*(b%10) + a', lambda a,b: a*(b%10) + a),
    ('a*(b%10)+a-(b//10)', lambda a,b: a*(b%10)+a-(b//10)),
    # Maybe op uses single-digit operations
    ('b*a*100', lambda a,b: a*b*100 if a*b<10 else None),
]

# Build the bij constraints
# Brute force: for each (op, transform), enumerate bij over chars_pct
# 10P8 = 1.8M - too slow. Constrain per-example and merge.

def per_example_bijs(e, op_fn, rl, rr, rres):
    lv,rv,res = e['input_value'][:2], e['input_value'][3:], e['output_value']
    LV = lv[::-1] if rl else lv
    RV = rv[::-1] if rr else rv
    RES = res[::-1] if rres else res
    char_e = sorted(set(LV+RV+RES))
    bijs = []
    for perm in itertools.permutations(range(10), len(char_e)):
        bij = dict(zip(char_e, perm))
        try:
            a = int(''.join(str(bij[c]) for c in LV))
            b = int(''.join(str(bij[c]) for c in RV))
        except: continue
        try: v = op_fn(a,b)
        except: continue
        if v is None or v<0: continue
        s = str(v)
        es = ''.join(str(bij[c]) for c in RES)
        if s == es or s.zfill(len(RES)) == es:
            bijs.append(bij)
    return bijs

count = 0
for opname, opfn in OPS:
    for rl in (False,True):
        for rr in (False,True):
            for rres in (False,True):
                # find shared bijs
                bset = None
                ok = True
                for e in exs_pct:
                    cands = per_example_bijs(e, opfn, rl, rr, rres)
                    if not cands: ok=False; break
                    if bset is None:
                        bset = cands
                    else:
                        merged = []
                        for b1 in bset:
                            for b2 in cands:
                                merge_ok=True; m=dict(b1)
                                for k,v in b2.items():
                                    if k in m and m[k]!=v: merge_ok=False; break
                                    m[k]=v
                                if merge_ok and len(set(m.values()))==len(m):
                                    merged.append(m)
                        bset = merged
                    if not bset: ok=False; break
                if ok and bset:
                    count += 1
                    print(f'op={opname} rl={rl} rr={rr} rres={rres}: {len(bset)} bijs')
                    for b in bset[:3]:
                        # filter to show only chars in pct
                        bij_relevant = {k:v for k,v in sorted(b.items())}
                        print(f'   {bij_relevant}')

print(f'\\n{count} configs found for %')
