"""Joint search across all 3 operators given : known."""
import json, itertools

p = json.loads(open('/home/kd/Desktop/proj/kaggle/nemotron/dataset/problems/d73ef5bf.jsonl').read())
ex = p['examples']

# Known: : is mul with bij {']': 7, '(': 0, "'": 8, '/': 3, '^': 4, '|': 6}
base_bij = {']': 7, '(': 0, "'": 8, '/': 3, '^': 4, '|': 6}
# Unknowns: $, ', ), \, ? (wait, ' is in base = 8 already; ? \ ) $ are unknowns)
# free digits: 1, 2, 5, 9
# That's 4 unknowns and 4 digits, perfect.

# For each assignment of $, ), \, ? to {1, 2, 5, 9}:
#   For each (op_kind, transform) for %:
#     check all 2 % examples
#   For each (op_kind, transform) for *:
#     check 1 * example
#   If consistent, found!

unknowns = ['$', ')', '\\', '?']
free_d = [1, 2, 5, 9]

# Many ops to try
OPS = {}
def add_op(name, fn): OPS[name] = fn
add_op('add', lambda a,b: a+b)
add_op('sub', lambda a,b: a-b)
add_op('mul', lambda a,b: a*b)
add_op('div', lambda a,b: a//b if b else None)
add_op('mod', lambda a,b: a%b if b else None)
add_op('abs_diff', lambda a,b: abs(a-b))
add_op('concat_ab', lambda a,b: a*100+b)
add_op('concat_ba', lambda a,b: b*100+a)
add_op('b_minus_a', lambda a,b: b-a)
add_op('a+2b', lambda a,b: a+2*b)
add_op('2a+b', lambda a,b: 2*a+b)
add_op('sum_sq', lambda a,b: a*a+b*b)
add_op('diff_sq', lambda a,b: (a-b)**2)
add_op('sum_sq2', lambda a,b: (a+b)**2)
add_op('pow', lambda a,b: a**b if b<=5 else None)
add_op('avg', lambda a,b: (a+b)//2)
add_op('dbl_sum', lambda a,b: 2*(a+b))
add_op('a*(a+b)', lambda a,b: a*(a+b))
add_op('b*(a+b)', lambda a,b: b*(a+b))
add_op('a*(b+1)', lambda a,b: a*(b+1))
add_op('b*(a+1)', lambda a,b: b*(a+1))
add_op('a_sq', lambda a,b: a*a)
add_op('b_sq', lambda a,b: b*b)
add_op('a_sq_plus_b', lambda a,b: a*a + b)
add_op('a_plus_b_sq', lambda a,b: a + b*b)
add_op('a*10+b', lambda a,b: a*10+b)
add_op('a*100+b_rev', lambda a,b: a*100 + b)
add_op('xor', lambda a,b: a^b)
add_op('or', lambda a,b: a|b)
add_op('and', lambda a,b: a&b)
add_op('a-b%10', lambda a,b: (a-b)%10 if b else None)
add_op('add_dig', lambda a,b: sum(int(c) for c in str(a)+str(b)))
add_op('a*b_minus_a', lambda a,b: a*b-a)
add_op('a*b_plus_a', lambda a,b: a*b+a)
add_op('a*b_minus_b', lambda a,b: a*b-b)
add_op('a*b_plus_b', lambda a,b: a*b+b)
add_op('a*b_minus_a_minus_b', lambda a,b: a*b-a-b)
add_op('a*b_plus_a_plus_b', lambda a,b: a*b+a+b)
add_op('(a*b)//(a+b)', lambda a,b: (a*b)//(a+b) if (a+b) else None)
add_op('(a*b)%(a+b)', lambda a,b: (a*b)%(a+b) if (a+b) else None)
add_op('a*b - 10', lambda a,b: a*b-10)
add_op('a+b - 10', lambda a,b: a+b-10)
add_op('a+b + 10', lambda a,b: a+b+10)
add_op('a*b + 10', lambda a,b: a*b+10)
add_op('a*b - 100', lambda a,b: a*b-100)
add_op('a*b mod 100', lambda a,b: (a*b)%100)
add_op('a*b mod 1000', lambda a,b: (a*b)%1000)
add_op('a*b mod 10000', lambda a,b: (a*b)%10000)
add_op('a+b mod 100', lambda a,b: (a+b)%100)
# Cross products with single digit
add_op('a0*b1+a1*b0', lambda a,b: (a//10)*(b%10) + (a%10)*(b//10))
add_op('a0+b1', lambda a,b: (a//10)+(b%10))
add_op('a1+b0', lambda a,b: (a%10)+(b//10))
add_op('a0*b0', lambda a,b: (a//10)*(b//10))
add_op('a1*b1', lambda a,b: (a%10)*(b%10))
add_op('a0+a1+b0+b1', lambda a,b: (a//10)+(a%10)+(b//10)+(b%10))
add_op('a0*b0+a1*b1', lambda a,b: (a//10)*(b//10)+(a%10)*(b%10))
add_op('a0*a1+b0*b1', lambda a,b: (a//10)*(a%10)+(b//10)*(b%10))
add_op('a+b dig sum', lambda a,b: sum(int(c) for c in str(a+b)))
add_op('a*b dig sum', lambda a,b: sum(int(c) for c in str(a*b)))
add_op('a+b reversed', lambda a,b: int(str(a+b)[::-1]))
add_op('a*b reversed', lambda a,b: int(str(a*b)[::-1]))

def apply_transform(lv_s, rv_s, res_s, rev_lv, rev_rv, rev_res):
    return (lv_s[::-1] if rev_lv else lv_s,
            rv_s[::-1] if rev_rv else rv_s,
            res_s[::-1] if rev_res else res_s)

def check(exs, op_fn, rl, rr, rres, bij):
    for e in exs:
        lv,rv,res = e['input_value'][:2], e['input_value'][3:], e['output_value']
        LV,RV,RES = apply_transform(lv,rv,res,rl,rr,rres)
        try:
            a = int(''.join(str(bij[c]) for c in LV))
            b = int(''.join(str(bij[c]) for c in RV))
        except KeyError: return False
        v = op_fn(a,b)
        if v is None or v<0: return False
        s = str(v)
        try:
            expected = ''.join(str(bij[c]) for c in RES)
        except KeyError: return False
        if not (s == expected or s.zfill(len(RES)) == expected):
            return False
    return True

from collections import defaultdict
by_op = defaultdict(list)
for e in ex:
    by_op[e['input_value'][2]].append(e)

exs_percent = by_op['%']
exs_colon = by_op[':']
exs_star = by_op['*']

solutions = []
for assign in itertools.permutations(free_d, len(unknowns)):
    bij = dict(base_bij)
    for c,d in zip(unknowns,assign):
        bij[c]=d
    # Must satisfy : mul (already known)
    if not check(exs_colon, lambda a,b: a*b, False, False, False, bij):
        continue
    # Find % op/transform
    pct_configs = []
    for op_name, op_fn in OPS.items():
        for rl in (False,True):
            for rr in (False,True):
                for rres in (False,True):
                    if check(exs_percent, op_fn, rl, rr, rres, bij):
                        pct_configs.append((op_name,rl,rr,rres))
    if not pct_configs: continue
    # Find * op/transform
    star_configs = []
    for op_name, op_fn in OPS.items():
        for rl in (False,True):
            for rr in (False,True):
                for rres in (False,True):
                    if check(exs_star, op_fn, rl, rr, rres, bij):
                        star_configs.append((op_name,rl,rr,rres))
    if not star_configs: continue
    solutions.append((bij, pct_configs, star_configs))
    print(f'\\nbij: {bij}')
    print(f'  % configs: {len(pct_configs)}')
    for c in pct_configs[:5]: print('   ', c)
    print(f'  * configs: {len(star_configs)}')
    for c in star_configs[:5]: print('   ', c)

print(f'\\nTotal solutions: {len(solutions)}')
