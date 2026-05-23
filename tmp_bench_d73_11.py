"""Find ALL configurations for : that yield the result.
Try many ops, not just mul."""
import json, itertools

p = json.loads(open('/home/kd/Desktop/proj/kaggle/nemotron/dataset/problems/d73ef5bf.jsonl').read())
ex = p['examples']
exs_colon = [e for e in ex if e['input_value'][2]==':']

# ex3: '\'\'' : '\'/' -> ']/(^' - 4 char result
# ex4: '^|' : '\'^' -> "/'|^" - 4 char result

# Brute: for every bij and op, check both : examples
# bij has 8 distinct chars used in : examples: ', /, ], (, ^, |
# Plus we need to assign to 6 chars from digits 0-9
# Try all 10P6 = 151200 -- a lot but doable

chars_colon = sorted(set(c for e in exs_colon for c in e['input_value']+e['output_value']) - {':'})
print('chars in :', chars_colon)

# All bijection assignments (10 P k)
def all_bij(chars):
    for perm in itertools.permutations(range(10), len(chars)):
        yield dict(zip(chars, perm))

OPS = [
    ('a+b', lambda a,b: a+b),
    ('a-b', lambda a,b: a-b),
    ('a*b', lambda a,b: a*b),
    ('a*b+a+b', lambda a,b: a*b+a+b),
    ('a*b+a', lambda a,b: a*b+a),
    ('a*b+b', lambda a,b: a*b+b),
    ('a*b-a-b', lambda a,b: a*b-a-b),
    ('a*b-a', lambda a,b: a*b-a),
    ('a*b-b', lambda a,b: a*b-b),
    ('a**2+b**2', lambda a,b: a*a+b*b),
    ('(a+b)**2', lambda a,b: (a+b)**2),
    ('a*100+b', lambda a,b: a*100+b),
    ('b*100+a', lambda a,b: b*100+a),
    ('a*1000+b', lambda a,b: a*1000+b),
    ('b*1000+a', lambda a,b: b*1000+a),
    ('a*b mod 10000', lambda a,b: (a*b)%10000),
    ('(a-b)*100', lambda a,b: abs(a-b)*100),
]

found = []
for opname, opfn in OPS:
    for rl in (False,True):
        for rr in (False,True):
            for rres in (False,True):
                # For both : examples, find shared bijections
                # We treat ' ' (single quote), '/', ']', '(', '^', '|' as 6 chars
                # Build per-example char constraints
                ok_bij = None
                for e in exs_colon:
                    lv,rv,res = e['input_value'][:2], e['input_value'][3:], e['output_value']
                    LV = lv[::-1] if rl else lv
                    RV = rv[::-1] if rr else rv
                    RES = res[::-1] if rres else res
                    char_e = list(set(LV+RV+RES))
                    cands = []
                    for perm in itertools.permutations(range(10), len(char_e)):
                        bij = dict(zip(char_e, perm))
                        try:
                            a = int(''.join(str(bij[c]) for c in LV))
                            b = int(''.join(str(bij[c]) for c in RV))
                            exp = int(''.join(str(bij[c]) for c in RES))
                        except: continue
                        try: v = opfn(a,b)
                        except: continue
                        if v is None or v<0: continue
                        s = str(v); es = ''.join(str(bij[c]) for c in RES)
                        if s == es or s.zfill(len(RES)) == es:
                            cands.append(bij)
                    if ok_bij is None:
                        ok_bij = cands
                    else:
                        merged = []
                        for b1 in ok_bij:
                            for b2 in cands:
                                merge_ok = True; m = dict(b1)
                                for k,v in b2.items():
                                    if k in m and m[k]!=v: merge_ok=False; break
                                    m[k] = v
                                if merge_ok and len(set(m.values()))==len(m):
                                    merged.append(m)
                        ok_bij = merged
                if ok_bij:
                    for b in ok_bij[:3]:
                        bij_str = {k:v for k,v in sorted(b.items())}
                        print(f'  : op={opname} rl={rl} rr={rr} rres={rres} bij={bij_str}')
                        found.append((opname,rl,rr,rres,b))

print(f'\\nTotal: {len(found)}')
