"""Look at % examples manually to find op."""
import json, itertools

p = json.loads(open('/home/kd/Desktop/proj/kaggle/nemotron/dataset/problems/d73ef5bf.jsonl').read())
ex = p['examples']

base_bij = {']': 7, '(': 0, "'": 8, '/': 3, '^': 4, '|': 6}
unknowns = ['$', ')', '\\', '?']
free_d = [1, 2, 5, 9]

# ex1: '](' % '?\\' = '\\|$'  -> LV=70, RV=?1 if \=1, RES=1|$ where |=6 -> 16$
# ex2: ')?' % '|/' = '\\$/' -> LV=)?, RV=63, RES=\$/

# Let's enumerate just what values produce 3-digit results matching pattern
for assign in itertools.permutations(free_d, 4):
    bij = dict(base_bij)
    for c,d in zip(unknowns, assign):
        bij[c]=d
    # ex1
    lv1 = bij[']']*10 + bij['(']
    rv1 = bij['?']*10 + bij['\\']
    res1 = bij['\\']*100 + bij['|']*10 + bij['$']
    # ex2
    lv2 = bij[')']*10 + bij['?']
    rv2 = bij['|']*10 + bij['/']
    res2 = bij['\\']*100 + bij['$']*10 + bij['/']
    # Try a bunch of ops on (a,b)
    for opname, opfn in [
        ('a+b', lambda a,b: a+b),
        ('a-b', lambda a,b: a-b),
        ('a*b', lambda a,b: a*b),
        ('a*b mod1000', lambda a,b: (a*b)%1000),
        ('a*b//10', lambda a,b: (a*b)//10),
        ('a*b - 10', lambda a,b: a*b-10),
        ('a*b - 100', lambda a,b: a*b-100),
        ('a*b+a', lambda a,b: a*b+a),
        ('a*b+b', lambda a,b: a*b+b),
        ('a*b+a+b', lambda a,b: a*b+a+b),
        ('a*b-a', lambda a,b: a*b-a),
        ('a*b-b', lambda a,b: a*b-b),
        ('(a+b)*10', lambda a,b: (a+b)*10),
        ('a*10+b', lambda a,b: a*10+b),
        ('a*100+b', lambda a,b: a*100+b),
        ('b*100+a', lambda a,b: b*100+a),
        ('a+b*10', lambda a,b: a+b*10),
        ('(a+b)**2', lambda a,b: (a+b)**2),
        ('a**2 + b**2', lambda a,b: a*a+b*b),
        ('a*b mod 100', lambda a,b: (a*b)%100),
        ('(a-b)**2', lambda a,b: (a-b)**2),
        ('(a+b)*5', lambda a,b: (a+b)*5),
        ('a*5+b', lambda a,b: a*5+b),
        ('5a+5b', lambda a,b: 5*a+5*b),
    ]:
        v1 = opfn(lv1, rv1)
        v2 = opfn(lv2, rv2)
        if v1 == res1 and v2 == res2:
            print(f'\\nFOUND: op={opname} bij={bij}')
            print(f'  ex1: {lv1} {opname} {rv1} = {v1} = {res1} OK')
            print(f'  ex2: {lv2} {opname} {rv2} = {v2} = {res2} OK')
        # Try with reverse_lv
        lv1r = bij['(']*10 + bij[']']
        rv1r = bij['\\']*10 + bij['?']
        res1r = bij['$']*100 + bij['|']*10 + bij['\\']
        lv2r = bij['?']*10 + bij[')']
        rv2r = bij['/']*10 + bij['|']
        res2r = bij['/']*100 + bij['$']*10 + bij['\\']
        for r1,r2,r3,name in [
            (lv1, rv1, res1, 'no_rev'),
            (lv1r, rv1, res1, 'rev_lv'),
            (lv1, rv1r, res1, 'rev_rv'),
            (lv1, rv1, res1r, 'rev_res'),
            (lv1r, rv1r, res1, 'rev_lv+rv'),
            (lv1r, rv1, res1r, 'rev_lv+res'),
            (lv1, rv1r, res1r, 'rev_rv+res'),
            (lv1r, rv1r, res1r, 'rev_all'),
        ]:
            v1 = opfn(r1, r2)
            # also for ex2 with same transform
            if name == 'no_rev': r2_lv, r2_rv, r2_res = lv2, rv2, res2
            elif name == 'rev_lv': r2_lv, r2_rv, r2_res = lv2r, rv2, res2
            elif name == 'rev_rv': r2_lv, r2_rv, r2_res = lv2, rv2r, res2
            elif name == 'rev_res': r2_lv, r2_rv, r2_res = lv2, rv2, res2r
            elif name == 'rev_lv+rv': r2_lv, r2_rv, r2_res = lv2r, rv2r, res2
            elif name == 'rev_lv+res': r2_lv, r2_rv, r2_res = lv2r, rv2, res2r
            elif name == 'rev_rv+res': r2_lv, r2_rv, r2_res = lv2, rv2r, res2r
            elif name == 'rev_all': r2_lv, r2_rv, r2_res = lv2r, rv2r, res2r
            v2 = opfn(r2_lv, r2_rv)
            if v1 == r3 and v2 == r2_res:
                print(f'\\nFOUND_R: op={opname} transform={name} bij={bij}')
                print(f'  ex1: {r1} {opname} {r2} = {v1} = {r3} OK')
                print(f'  ex2: {r2_lv} {opname} {r2_rv} = {v2} = {r2_res} OK')
