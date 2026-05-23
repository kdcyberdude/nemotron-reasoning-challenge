"""Examine % example - look at what relationship could fit.
Given known bij[$,)] floating, can we determine bij completely?
"""
import json, itertools

p = json.loads(open('/home/kd/Desktop/proj/kaggle/nemotron/dataset/problems/d73ef5bf.jsonl').read())

base_bij = {']': 7, '(': 0, "'": 8, '/': 3, '^': 4, '|': 6}
# unknowns: $ ) \\ ?
# free: 1 2 5 9

# Brute: for every bij assignment, look for any operator that consistently maps both % examples.
# Including operators that consider sign char (first char of result = sign).

def lv_int(s, bij): return bij[s[0]]*10+bij[s[1]]
def rv_int(s, bij): return bij[s[0]]*10+bij[s[1]]

ex = p['examples']
exs_pct = [e for e in ex if e['input_value'][2]=='%']

for sign_char in [None] + list("$\\?)|/'(^]") :
    # Each bij assignment
    for assign in itertools.permutations([1,2,5,9], 4):
        bij = dict(base_bij)
        for c,d in zip(['$', ')', '\\', '?'], assign):
            bij[c] = d
        # Reconstruct each example
        # If sign_char is set, first char of result is sign indicator (NEG)
        # and the abs value is the remaining chars
        valid_for_both = True
        ab_pairs = []
        for e in exs_pct:
            lv = e['input_value'][:2]
            rv = e['input_value'][3:]
            res = e['output_value']
            a = bij[lv[0]]*10+bij[lv[1]]
            b = bij[rv[0]]*10+bij[rv[1]]
            if sign_char is not None and res[0] == sign_char:
                rest = res[1:]
                neg = True
            else:
                rest = res
                neg = False
            val = int(''.join(str(bij[c]) for c in rest))
            if neg: val = -val
            ab_pairs.append((a, b, val, lv, rv, res, rest))
        # Now check if a single op fits both
        # Try a bunch of ops
        for opname, opfn in [
            ('a+b', lambda a,b: a+b),
            ('a-b', lambda a,b: a-b),
            ('b-a', lambda a,b: b-a),
            ('a*b', lambda a,b: a*b),
            ('a*b mod 100', lambda a,b: (a*b)%100),
            ('a*b mod 1000', lambda a,b: (a*b)%1000),
            ('a/b', lambda a,b: a//b if b else None),
            ('b/a', lambda a,b: b//a if a else None),
            ('a%b', lambda a,b: a%b if b else None),
            ('b%a', lambda a,b: b%a if a else None),
            ('abs(a-b)', lambda a,b: abs(a-b)),
            ('a*b-100', lambda a,b: a*b-100),
            ('a*b-10', lambda a,b: a*b-10),
            ('a*b-1000', lambda a,b: a*b-1000),
        ]:
            results = []
            for a,b,v,*_ in ab_pairs:
                try: r = opfn(a,b)
                except: r = None
                results.append(r == v)
            if all(results):
                print(f'sign={sign_char!r} bij={ {k:bij[k] for k in ["$",")","\\\\","?"]} } op={opname}: {ab_pairs}')
