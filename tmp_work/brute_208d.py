#!/usr/bin/env python3
"""Smart brute search: filter by + and - constraints, then check *."""
import itertools, math, time

examples = [
    ('#}', '+', '{%', '}$$'),
    ('%#', '*', '%[', '&:[['),
    ('}%', '-', '&[', '[$'),
    ('<&', '+', ':$', ':#'),
    ('}%', '*', '&#', '}[$%'),
]

all_chars = set()
for a, op, b, o in examples:
    all_chars.update(a + b + o)
all_chars.update('[&<>')  # question chars
chars = sorted(all_chars)
print(f'chars: {chars} count={len(chars)}')

# Make ops table
def make_ops():
    O = {}
    O['add'] = lambda a,b: a+b
    O['sub'] = lambda a,b: a-b
    O['mul'] = lambda a,b: a*b
    O['b_minus_a'] = lambda a,b: b-a
    O['abs_diff'] = lambda a,b: abs(a-b)
    O['xor'] = lambda a,b: a^b
    O['dbl_sum'] = lambda a,b: 2*(a+b)
    O['concat_ab'] = lambda a,b: a*100+b
    O['concat_ba'] = lambda a,b: b*100+a
    O['cross_mul'] = lambda a,b: (a//10)*(b//10)+(a%10)*(b%10)
    O['cross_mul_r'] = lambda a,b: (a//10)*(b%10)+(a%10)*(b//10)
    O['dig_add_m10'] = lambda a,b: ((a//10+b//10)%10)*10+(a%10+b%10)%10
    O['dig_sub_m10'] = lambda a,b: ((a//10-b//10)%10)*10+(a%10-b%10)%10
    O['dig_abs_diff'] = lambda a,b: abs(a//10-b//10)*10+abs(a%10-b%10)
    O['dig_sum_sum'] = lambda a,b: (a//10+a%10)+(b//10+b%10)
    O['dig_sum_diff'] = lambda a,b: (a//10+a%10)-(b//10+b%10)
    O['dig_prod_sum'] = lambda a,b: (a//10)*(a%10)+(b//10)*(b%10)
    O['dig_prod_diff'] = lambda a,b: (a//10)*(a%10)-(b//10)*(b%10)
    O['det'] = lambda a,b: (a//10)*(b%10)-(a%10)*(b//10)
    O['abs_det'] = lambda a,b: abs((a//10)*(b%10)-(a%10)*(b//10))
    O['pow2_a'] = lambda a,b: a*a
    O['pow2_b'] = lambda a,b: b*b
    O['gcd'] = lambda a,b: math.gcd(a,b) if (a or b) else 0
    O['bitwise_or'] = lambda a,b: a|b
    O['bitwise_and'] = lambda a,b: a&b
    O['dig_xor'] = lambda a,b: (a//10^b//10)*10+(a%10^b%10)
    O['dig_or'] = lambda a,b: (a//10|b//10)*10+(a%10|b%10)
    O['dig_and'] = lambda a,b: (a//10&b//10)*10+(a%10&b%10)
    O['prod_digits'] = lambda a,b: (a//10)*(a%10)*(b//10)*(b%10)
    O['avg_floor'] = lambda a,b: (a+b)//2
    O['interleave_ab'] = lambda a,b: (a//10)*1000+(b//10)*100+(a%10)*10+(b%10)
    O['interleave_ba'] = lambda a,b: (b//10)*1000+(a//10)*100+(b%10)*10+(a%10)
    O['ab_plus_ba'] = lambda a,b: (a*100+b)+(b*100+a)
    O['a2_plus_b2'] = lambda a,b: a*a+b*b
    O['a2_minus_b2'] = lambda a,b: a*a-b*b
    O['sum_sq'] = lambda a,b: (a+b)**2
    O['diff_sq'] = lambda a,b: (a-b)**2
    O['mul_plus_sum'] = lambda a,b: a*b+a+b
    O['mul_minus_sum'] = lambda a,b: a*b-a-b
    O['a_plus_2b'] = lambda a,b: a+2*b
    O['2a_plus_b'] = lambda a,b: 2*a+b
    O['a_minus_2b'] = lambda a,b: a-2*b
    O['2a_minus_b'] = lambda a,b: 2*a-b
    O['b_minus_2a'] = lambda a,b: b-2*a
    O['2b_minus_a'] = lambda a,b: 2*b-a
    O['triple_sum'] = lambda a,b: 3*(a+b)
    O['3a'] = lambda a,b: 3*a
    O['3b'] = lambda a,b: 3*b
    O['4a'] = lambda a,b: 4*a
    O['4b'] = lambda a,b: 4*b
    O['ab_plus_a'] = lambda a,b: a*b+a
    O['ab_plus_b'] = lambda a,b: a*b+b
    O['ab_minus_a'] = lambda a,b: a*b-a
    O['ab_minus_b'] = lambda a,b: a*b-b
    O['a2_plus_b'] = lambda a,b: a*a+b
    O['b2_plus_a'] = lambda a,b: b*b+a
    O['a2_minus_b'] = lambda a,b: a*a-b
    O['b2_minus_a'] = lambda a,b: b*b-a
    O['mul_dig0_a'] = lambda a,b: (a%10)*b
    O['mul_dig1_a'] = lambda a,b: (a//10)*b
    O['mul_dig0_b'] = lambda a,b: a*(b%10)
    O['mul_dig1_b'] = lambda a,b: a*(b//10)
    O['dig_sum_product'] = lambda a,b: (a//10+a%10)*(b//10+b%10)
    O['rev_a_cat_b'] = lambda a,b: int(f'{int(str(a)[::-1])}{b}') if a >= 0 and b >= 0 else None
    O['a_cat_rev_b'] = lambda a,b: int(f'{a}{int(str(b)[::-1])}') if a >= 0 and b >= 0 else None
    O['rev_sum'] = lambda a,b: int(str(a+b)[::-1]) if a+b >= 0 else None
    return O

OPS = make_ops()

def parse(s, m):
    v = 0
    for c in s:
        v = v * 10 + m[c]
    return v

def transform_v(v, rev, length):
    if not rev:
        return v
    s = str(v).zfill(length)
    return int(s[::-1])

# Group by op
by_op = {}
for a, op, b, o in examples:
    by_op.setdefault(op, []).append((a, b, o))

def find_op(op_examples, m, op_set=None):
    if op_set is None:
        op_set = OPS
    found = []
    for kname, kfn in op_set.items():
        for rl in [False, True]:
            for rr in [False, True]:
                for rres in [False, True]:
                    ok = True
                    for a, b, o in op_examples:
                        try:
                            av = parse(a, m); bv = parse(b, m); ov = parse(o, m)
                            an = transform_v(av, rl, len(a))
                            bn = transform_v(bv, rr, len(b))
                            r = kfn(an, bn)
                            if r is None:
                                ok = False
                                break
                            tgt = transform_v(ov, rres, len(o))
                            if r != tgt:
                                ok = False
                                break
                        except Exception:
                            ok = False
                            break
                    if ok:
                        found.append((kname, rl, rr, rres))
    return found

t0 = time.time()
results = []
total = math.factorial(len(chars)) if len(chars) <= 10 else 0
print(f'Searching {total} bijections')

for i, perm in enumerate(itertools.permutations(range(10), len(chars))):
    if i % 100000 == 0 and i:
        print(f'  {i:>8d}/{total} ({i*100/total:.1f}%) elapsed={time.time()-t0:.1f}s found={len(results)}', flush=True)
    m = dict(zip(chars, perm))
    plus = find_op(by_op['+'], m)
    if not plus:
        continue
    minus = find_op(by_op['-'], m)
    if not minus:
        continue
    star = find_op(by_op['*'], m)
    if not star:
        continue
    results.append((m, plus, minus, star))
    print(f'FOUND #{len(results)}: bij={m}')
    print(f'  +: {plus[:3]}')
    print(f'  -: {minus[:3]}')
    print(f'  *: {star[:3]}')
    if len(results) >= 5:
        break

print(f'Total found: {len(results)}, total time {time.time()-t0:.1f}s')
