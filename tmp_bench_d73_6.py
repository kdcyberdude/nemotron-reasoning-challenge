"""Try many ops for % examples with fixed bij base + \\=1."""
import json, itertools

p = json.loads(open('/home/kd/Desktop/proj/kaggle/nemotron/dataset/problems/d73ef5bf.jsonl').read())

# Fixed bij parts
bij_part = {']': 7, '(': 0, "'": 8, '/': 3, '^': 4, '|': 6, '\\': 1}
# Unknowns: $, ), ?  with digits in {2, 5, 9}
unknowns = ['$', ')', '?']
free = [2, 5, 9]

# ex1: LV='](' = 70, RV='?\\'  RES='\\|$'
# ex2: LV=')?' , RV='|/' = 63 RES='\\$/' = 1$3

def lv_int(s, bij): return bij[s[0]]*10+bij[s[1]]
def rv_int(s, bij): return bij[s[0]]*10+bij[s[1]]
def res_int(s, bij):
    v=0
    for c in s: v = v*10+bij[c]
    return v

# Many candidate ops, including unusual ones
OPS = [
    ('a+b', lambda a,b: a+b),
    ('a-b', lambda a,b: a-b),
    ('b-a', lambda a,b: b-a),
    ('a*b', lambda a,b: a*b),
    ('a*b mod 1000', lambda a,b: (a*b)%1000),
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
    ('a%b', lambda a,b: a%b if b else None),
    ('b%a', lambda a,b: b%a if a else None),
    ('a//b', lambda a,b: a//b if b else None),
    ('b//a', lambda a,b: b//a if a else None),
    ('a*10+b', lambda a,b: a*10+b),
    ('b*10+a', lambda a,b: b*10+a),
    ('a*100+b', lambda a,b: a*100+b),
    ('b*100+a', lambda a,b: b*100+a),
    ('a*b mod 100', lambda a,b: (a*b)%100),
    ('a*b mod 10', lambda a,b: (a*b)%10),
    ('a*10+b mod 100', lambda a,b: (a*10+b)%100),
    ('abs(a-b)*10', lambda a,b: abs(a-b)*10),
    ('a XOR b', lambda a,b: a^b),
    ('digit sum a+b', lambda a,b: sum(int(c) for c in str(a)+str(b))),
    ('a*100-b', lambda a,b: a*100-b),
    ('a+b*100', lambda a,b: a+b*100),
    ('a*100+b reversed', lambda a,b: int(str(a*100+b)[::-1])),
    ('reverse of a+b', lambda a,b: int(str(a+b)[::-1])),
    ('reverse of a*b', lambda a,b: int(str(a*b)[::-1])),
    ('a*b, drop last', lambda a,b: (a*b)//10 if a*b>=10 else a*b),
    ('a*b, drop first', lambda a,b: (a*b)%(10**(len(str(a*b))-1)) if a*b>=10 else a*b),
    ('a+b, padded reversed', lambda a,b: int(str(a+b).zfill(3)[::-1])),
    ('a-b, padded reversed', lambda a,b: int(str(abs(a-b)).zfill(3)[::-1])),
    ('a OR b', lambda a,b: a|b),
    ('a AND b', lambda a,b: a&b),
    ('a*2+b', lambda a,b: a*2+b),
    ('2a+3b', lambda a,b: 2*a+3*b),
    ('3a+2b', lambda a,b: 3*a+2*b),
    ('a*b mod 99', lambda a,b: (a*b)%99),
    ('a*b//99', lambda a,b: (a*b)//99),
    ('a*b sum of digits triplet', lambda a,b: a*b),  # placeholder
    ('a*(b%10)', lambda a,b: a*(b%10)),
    ('a*(b//10)', lambda a,b: a*(b//10)),
    ('(a%10)*b', lambda a,b: (a%10)*b),
    ('(a//10)*b', lambda a,b: (a//10)*b),
    ('(a%10)*(b%10)+(a//10)*(b//10)', lambda a,b: (a%10)*(b%10)+(a//10)*(b//10)),
    ('(a%10)*(b//10)+(a//10)*(b%10)', lambda a,b: (a%10)*(b//10)+(a//10)*(b%10)),
    ('a%10 + b%10', lambda a,b: (a%10)+(b%10)),
    ('a//10 + b//10', lambda a,b: (a//10)+(b//10)),
    ('LV*RV+RV', lambda a,b: a*b+b),
    ('LV*RV+LV', lambda a,b: a*b+a),
    ('a*b - 200', lambda a,b: a*b-200),
    ('a*b + 1000', lambda a,b: a*b+1000),
    ('a*b // 5', lambda a,b: (a*b)//5),
    ('a + b*a', lambda a,b: a + b*a),
    ('lv+rv with carry', lambda a,b: a+b),
]

for assign in itertools.permutations(free, 3):
    bij = dict(bij_part)
    for c,d in zip(unknowns, assign):
        bij[c] = d
    # ex1
    lv1 = bij[']']*10+bij['(']  # 70
    rv1 = bij['?']*10+bij['\\']
    res1 = bij['\\']*100 + bij['|']*10 + bij['$']
    # ex2
    lv2 = bij[')']*10+bij['?']
    rv2 = bij['|']*10+bij['/']  # 63
    res2 = bij['\\']*100 + bij['$']*10 + bij['/']
    # also enumerate all transforms
    for rl in (False,True):
        for rr in (False,True):
            for rres in (False,True):
                # ex1 inputs
                a1 = bij[(']'  if not rl else '(')]*10 + bij[(  '(' if not rl else ']')]
                b1 = bij[('?' if not rr else '\\')]*10 + bij[('\\' if not rr else '?')]
                if rres:
                    r1 = bij['$']*100 + bij['|']*10 + bij['\\']
                else:
                    r1 = bij['\\']*100 + bij['|']*10 + bij['$']
                # ex2 inputs
                a2 = bij[(')' if not rl else '?')]*10 + bij[('?' if not rl else ')')]
                b2 = bij[('|' if not rr else '/')]*10 + bij[('/' if not rr else '|')]
                if rres:
                    r2 = bij['/']*100 + bij['$']*10 + bij['\\']
                else:
                    r2 = bij['\\']*100 + bij['$']*10 + bij['/']
                for opname, opfn in OPS:
                    try:
                        v1 = opfn(a1, b1)
                        v2 = opfn(a2, b2)
                    except: continue
                    if v1 is None or v2 is None: continue
                    if v1 == r1 and v2 == r2:
                        print(f'FOUND: op={opname} rl={rl} rr={rr} rres={rres} bij={bij}')
                        print(f'  ex1: {a1} {opname} {b1} = {v1} = {r1}')
                        print(f'  ex2: {a2} {opname} {b2} = {v2} = {r2}')
