"""Search * ex5 more broadly with base bij."""
import json, itertools

p = json.loads(open('/home/kd/Desktop/proj/kaggle/nemotron/dataset/problems/d73ef5bf.jsonl').read())

base_bij = {']': 7, '(': 0, "'": 8, '/': 3, '^': 4, '|': 6}
# unknowns: $, ), \\, ?
# Note: ex5: '\\' \\' = '\\\\' as two chars both '\\'
# ex5: LV='\'^', op='*', RV='\\\\', RES=']/'
# LV='\'' '^' so LV digits are 8, 4 = 84
# RV='\\' '\\' so RV = `\``\` = (d, d) where d = bij[\]
# RES = ']' '/' = 7, 3 = 73

unknowns = ['$', ')', '\\', '?']
free = [1, 2, 5, 9]

# Try many ops on ex5 only
for assign in itertools.permutations(free, 4):
    bij = dict(base_bij)
    for c,d in zip(unknowns, assign): bij[c]=d
    a = bij["'"]*10 + bij['^']  # 84
    b = bij['\\']*10 + bij['\\']
    r = bij[']']*10 + bij['/']
    # Try all ops, transforms
    for rl in (False,True):
        for rr in (False,True):
            for rres in (False,True):
                aa = a if not rl else int(str(a)[::-1])
                bb = b if not rr else int(str(b)[::-1])
                rr_ = r if not rres else int(str(r)[::-1])
                for opname, opfn in [
                    ('a+b',lambda a,b:a+b),('a-b',lambda a,b:a-b),('b-a',lambda a,b:b-a),
                    ('a*b',lambda a,b:a*b),('a*b mod 100',lambda a,b:(a*b)%100),
                    ('a/b',lambda a,b:a//b if b else None),
                    ('a%b',lambda a,b:a%b if b else None),
                    ('a+b mod 100', lambda a,b:(a+b)%100),
                    ('abs(a-b)', lambda a,b:abs(a-b)),
                    ('a XOR b', lambda a,b:a^b),
                    ('a OR b', lambda a,b:a|b),
                    ('a AND b', lambda a,b:a&b),
                    ('(a+b)//2', lambda a,b:(a+b)//2),
                    ('a*b mod 10', lambda a,b:(a*b)%10),
                    ('a-b mod 100', lambda a,b: (a-b)%100),
                    ('a*b//10', lambda a,b: (a*b)//10),
                    ('a*b//100', lambda a,b: (a*b)//100),
                    ('a+b reversed', lambda a,b:int(str(a+b)[::-1])),
                    ('a-b reversed', lambda a,b: int(str(abs(a-b))[::-1])),
                    ('a*b reversed', lambda a,b:int(str(a*b)[::-1])),
                ]:
                    try: v = opfn(aa, bb)
                    except: continue
                    if v is None or v<0: continue
                    if v == rr_:
                        # also store for later compatibility check
                        print(f'ex5: a={aa} b={bb} {opname} = {v} = {rr_} (rl={rl} rr={rr} rres={rres}) bij_extra={ {k:bij[k] for k in unknowns} }')
