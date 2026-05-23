"""Full joint search: enumerate all bij + all op/transform for %, check consistency."""
import json, itertools

p = json.loads(open('/home/kd/Desktop/proj/kaggle/nemotron/dataset/problems/d73ef5bf.jsonl').read())

base_bij = {']': 7, '(': 0, "'": 8, '/': 3, '^': 4, '|': 6}
unknowns = ['$', ')', '\\', '?']
free = [1, 2, 5, 9]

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
    ('a*10+b mod 100', lambda a,b: (a*10+b)%100),
    ('abs(a-b)*10', lambda a,b: abs(a-b)*10),
    ('a XOR b', lambda a,b: a^b),
    ('a+b reversed', lambda a,b: int(str(a+b)[::-1])),
    ('a-b reversed', lambda a,b: int(str(abs(a-b)).zfill(2)[::-1])),
    ('a*b reversed', lambda a,b: int(str(a*b)[::-1])),
    ('(a+b)//2', lambda a,b: (a+b)//2),
    ('a OR b', lambda a,b: a|b),
    ('a AND b', lambda a,b: a&b),
    ('a*2+b', lambda a,b: a*2+b),
    ('2a+3b', lambda a,b: 2*a+3*b),
    ('3a+2b', lambda a,b: 3*a+2*b),
    ('a%10 + b%10', lambda a,b: (a%10)+(b%10)),
    ('a//10 + b//10', lambda a,b: (a//10)+(b//10)),
    ('a + (b%10)', lambda a,b: a + (b%10)),
    ('a + (b//10)', lambda a,b: a + (b//10)),
    ('a * (b%10)', lambda a,b: a * (b%10)),
    ('a * (b//10)', lambda a,b: a * (b//10)),
    ('(a%10) * b', lambda a,b: (a%10) * b),
    ('(a//10) * b', lambda a,b: (a//10) * b),
    ('a OR b mul 10', lambda a,b: (a|b)*10),
    ('a + 100', lambda a,b: a+100),
    ('a*2', lambda a,b: 2*a),
    ('a + (b-a)*2', lambda a,b: a + (b-a)*2),
    ('repeat a', lambda a,b: a*101),  # 70 -> 7070? Not 3-digit
    ('a + b*b', lambda a,b: a + b*b),
    ('b * a // 100', lambda a,b: (a*b)//100),
    ('a*b - a*b//100*100', lambda a,b: (a*b) - (a*b)//100 * 100),
    ('(a+b)*(a-b)', lambda a,b: (a+b)*(a-b) if a>=b else None),
    ('a*(b+1)', lambda a,b: a*(b+1)),
    ('b*(a+1)', lambda a,b: b*(a+1)),
    ('a*(a+b)', lambda a,b: a*(a+b)),
    ('b*(a+b)', lambda a,b: b*(a+b)),
    ('a*(b-1)', lambda a,b: a*(b-1)),
    ('b*(a-1)', lambda a,b: b*(a-1)),
    ('a*b - 10*a', lambda a,b: a*b - 10*a),
    ('a*b - 10*b', lambda a,b: a*b - 10*b),
]

def lv_int(s, bij): return bij[s[0]]*10+bij[s[1]]

ex = p['examples']
from collections import defaultdict
by_op = defaultdict(list)
for e in ex:
    by_op[e['input_value'][2]].append(e)
exs_p = by_op['%']
exs_c = by_op[':']
exs_s = by_op['*']

def check_op(exs, op_fn, rl, rr, rres, bij):
    for e in exs:
        lv,rv,res = e['input_value'][:2], e['input_value'][3:], e['output_value']
        LV = lv[::-1] if rl else lv
        RV = rv[::-1] if rr else rv
        RES = res[::-1] if rres else res
        try:
            a = int(''.join(str(bij[c]) for c in LV))
            b = int(''.join(str(bij[c]) for c in RV))
            exp = int(''.join(str(bij[c]) for c in RES))
        except: return False
        try: v = op_fn(a,b)
        except: return False
        if v is None or v < 0: return False
        s = str(v)
        exp_s = ''.join(str(bij[c]) for c in RES)
        if not (s == exp_s or s.zfill(len(RES)) == exp_s):
            return False
    return True

solutions = []
for assign in itertools.permutations(free, 4):
    bij = dict(base_bij)
    for c,d in zip(unknowns, assign): bij[c] = d
    # : with mul rl=rr=rres=False - must hold
    if not check_op(exs_c, lambda a,b: a*b, False, False, False, bij):
        continue
    # Find % configs
    pct_configs = []
    for opname, opfn in OPS:
        for rl in (False,True):
            for rr in (False,True):
                for rres in (False,True):
                    if check_op(exs_p, opfn, rl, rr, rres, bij):
                        pct_configs.append((opname,rl,rr,rres))
    # Find * configs
    star_configs = []
    for opname, opfn in OPS:
        for rl in (False,True):
            for rr in (False,True):
                for rres in (False,True):
                    if check_op(exs_s, opfn, rl, rr, rres, bij):
                        star_configs.append((opname,rl,rr,rres))
    if pct_configs and star_configs:
        solutions.append((bij, pct_configs, star_configs))
        print(f'\\nbij assign: {dict(zip(unknowns, assign))}')
        print(f'  % configs: {len(pct_configs)}')
        for c in pct_configs[:10]: print('   ', c)
        print(f'  * configs: {len(star_configs)}')
        for c in star_configs[:5]: print('   ', c)

print(f'\\n{len(solutions)} bij yielded configs for both % and *')
