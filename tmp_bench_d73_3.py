"""For each % example, find what op/transform matches given extended bij."""
import json, itertools

p = json.loads(open('/home/kd/Desktop/proj/kaggle/nemotron/dataset/problems/d73ef5bf.jsonl').read())
ex = p['examples']

# Bij from sub on *
bij = {']': 7, '(': 0, "'": 8, '/': 3, '^': 4, '|': 6, '\\': 1}
# free digits for $ ? )  = {2, 5, 9} (one of each)
print('bij:', bij)
# % examples
for e in ex:
    if e['input_value'][2] != '%': continue
    lv,rv,res = e['input_value'][:2], e['input_value'][3:], e['output_value']
    print(f'\n{e["input_value"]!r} -> {e["output_value"]!r}')
    print(f'  LV={lv!r} RV={rv!r} RES={res!r}')
    # try all assignments to unknowns
    all_e = list(set(lv+rv+res))
    unknown = [c for c in all_e if c not in bij]
    used_d = set(bij.values())
    free_d = [d for d in range(10) if d not in used_d]
    print(f'  unknowns: {unknown}, free_d: {free_d}')
    matches = []
    for assign in itertools.permutations(free_d, len(unknown)):
        bij2 = dict(bij)
        for c,d in zip(unknown,assign):
            bij2[c]=d
        for rl in (False,True):
            for rr in (False,True):
                for rres in (False,True):
                    LV = lv[::-1] if rl else lv
                    RV = rv[::-1] if rr else rv
                    RES = res[::-1] if rres else res
                    a = int(''.join(str(bij2[c]) for c in LV))
                    b = int(''.join(str(bij2[c]) for c in RV))
                    exp = int(''.join(str(bij2[c]) for c in RES))
                    # try all binary operations
                    candidates = {
                        'add':a+b,'sub':a-b,'mul':a*b,
                        'div':a//b if b else None,'mod':a%b if b else None,
                        'abs_diff':abs(a-b),'concat_ab':a*100+b,'concat_ba':b*100+a,
                        'pow':a**b if b<=5 else None, '2a+b':2*a+b,'a+2b':a+2*b,
                        'sum_sq':a*a+b*b,'diff_sq':(a-b)**2,'b_minus_a':b-a,
                        '3a':3*a,'3b':3*b,'4a':4*a,'a_plus_b_squared':(a+b)**2,
                        'avg':(a+b)//2,'avg2':(a+b)*2,'mul10a_plus_b':a*10+b,
                        'a*(a+b)':a*(a+b),'b*(a+b)':b*(a+b),
                        '(a+b)*2':(a+b)*2,
                    }
                    for name,v in candidates.items():
                        if v is None: continue
                        if v == exp:
                            matches.append((name,rl,rr,rres,bij2,a,b,exp))
                        # Try leading zero padded match
                        if v >= 0 and str(v).zfill(len(RES)) == ''.join(str(bij2[c]) for c in RES):
                            matches.append((name+'(zfill)',rl,rr,rres,bij2,a,b,exp))
    # uniquify
    seen=set()
    for m in matches:
        key = (m[0],m[1],m[2],m[3])
        if key in seen: continue
        seen.add(key)
        print(f'  MATCH: {m[0]} rl={m[1]} rr={m[2]} rres={m[3]}: a={m[5]} b={m[6]} exp={m[7]} bij_extra={ {k:v for k,v in m[4].items() if k not in bij} }')
