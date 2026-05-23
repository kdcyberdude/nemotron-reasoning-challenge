"""Find consistent global bijection for d73ef5bf across all examples."""
import json, itertools

p = json.loads(open('/home/kd/Desktop/proj/kaggle/nemotron/dataset/problems/d73ef5bf.jsonl').read())
ex = p['examples']
val_chars = ['$', "'", '(', ')', '/', '?', '\\', ']', '^', '|']

def op_add(a,b): return a+b
def op_sub(a,b): return a-b
def op_mul(a,b): return a*b
def op_div(a,b): return a//b if b else None
def op_mod(a,b): return a%b if b else None
def op_abs_diff(a,b): return abs(a-b)
def op_concat(a,b): return a*100+b
def op_concat_rev(a,b): return b*100+a
def op_sum_dig(a,b):
    s = 0
    for x in (a,b):
        while x: s+=x%10; x//=10
    return s
def op_pow(a,b):
    try: return a**b if b<=10 else None
    except: return None
def op_xor(a,b): return a^b
def op_or(a,b): return a|b
def op_and(a,b): return a&b
def op_max(a,b): return max(a,b)
def op_min(a,b): return min(a,b)
def op_diff_sq(a,b): return (a-b)**2
def op_sum_sq(a,b): return a*a + b*b
def op_prod_sum(a,b): return a*b + a + b
def op_b_minus_a(a,b): return b-a
def op_a_sq(a,b): return a*a
def op_b_sq(a,b): return b*b
def op_2a_plus_b(a,b): return 2*a+b
def op_a_plus_2b(a,b): return a+2*b
def op_3a(a,b): return 3*a
def op_a_plus_2(a,b): return a+2
def op_lv_mul10(a,b): return a*b*10
def op_avg(a,b): return (a+b)//2
def op_dbl_a(a,b): return 2*a
def op_dbl_b(a,b): return 2*b
def op_dbl_sum(a,b): return 2*(a+b)
def op_sum_squared(a,b): return (a+b)**2

OPS = {
    'add':op_add, 'sub':op_sub, 'mul':op_mul, 'div':op_div, 'mod':op_mod,
    'abs_diff':op_abs_diff, 'concat':op_concat, 'concat_rev':op_concat_rev,
    'sum_dig':op_sum_dig, 'pow':op_pow, 'xor':op_xor, 'or':op_or, 'and':op_and,
    'max':op_max, 'min':op_min, 'diff_sq':op_diff_sq, 'sum_sq':op_sum_sq,
    'prod_sum':op_prod_sum, 'b_minus_a':op_b_minus_a,
    'a_sq':op_a_sq, 'b_sq':op_b_sq, '2a+b':op_2a_plus_b, 'a+2b':op_a_plus_2b,
    '3a':op_3a, 'lv_mul10':op_lv_mul10, 'avg':op_avg,
    'dbl_a':op_dbl_a, 'dbl_b':op_dbl_b, 'dbl_sum':op_dbl_sum,
    'sum_sq2':op_sum_squared,
}

def apply_transform(lv_s, rv_s, res_s, rev_lv, rev_rv, rev_res):
    return (lv_s[::-1] if rev_lv else lv_s,
            rv_s[::-1] if rev_rv else rv_s,
            res_s[::-1] if rev_res else res_s)

# Known from previous run: : is mul, with bij {']': 7, '(': 0, "'": 8, '/': 3, '^': 4, '|': 6}
# Let's start with this base bij and extend it
base_bij = {']': 7, '(': 0, "'": 8, '/': 3, '^': 4, '|': 6}
used_digits = set(base_bij.values())
free_digits = set(range(10)) - used_digits
print('Base bij:', base_bij)
print('Free digits:', free_digits)

# Now find configs for : examples that match base_bij
# Then find op for % and * that's consistent

from collections import defaultdict
by_op = defaultdict(list)
for e in ex:
    by_op[e['input_value'][2]].append(e)

def check_op_config(exs, op_fn, rl, rr, rres, bij_init):
    """Try to extend bij_init across all exs given op/transform. Return list of bij solutions."""
    bijs = [dict(bij_init)]
    for e in exs:
        lv,rv,res = e['input_value'][:2], e['input_value'][3:], e['output_value']
        LV,RV,RES = apply_transform(lv,rv,res,rl,rr,rres)
        new_bijs = []
        chars_lv,chars_rv,chars_res = list(LV),list(RV),list(RES)
        all_e = list(set(chars_lv+chars_rv+chars_res))
        for bij in bijs:
            unknown = [c for c in all_e if c not in bij]
            used_d = set(bij.values())
            free_d = [d for d in range(10) if d not in used_d]
            if len(unknown) > len(free_d):
                continue
            for assign in itertools.permutations(free_d, len(unknown)):
                bij2 = dict(bij)
                for c,d in zip(unknown,assign):
                    bij2[c] = d
                try:
                    a = int(''.join(str(bij2[c]) for c in chars_lv))
                    b = int(''.join(str(bij2[c]) for c in chars_rv))
                except: continue
                v = op_fn(a,b)
                if v is None or v<0: continue
                s = str(v)
                expected = ''.join(str(bij2[c]) for c in chars_res)
                if s == expected or s.zfill(len(chars_res)) == expected:
                    new_bijs.append(bij2)
        bijs = new_bijs
        if not bijs: return []
    return bijs

# verify : with mul
print('\\n--- Checking : ops with mul ---')
exs_colon = by_op[':']
for rl in (False,True):
    for rr in (False,True):
        for rres in (False,True):
            bijs = check_op_config(exs_colon, op_mul, rl, rr, rres, {})
            if bijs:
                print(f'mul rl={rl} rr={rr} rres={rres}: {len(bijs)} bijs')
                for b in bijs[:5]: print('  ', b)

# Now find ops for % and *, requiring compatibility
print('\\n--- Checking % ops ---')
exs_p = by_op['%']
results = []
for op_name, op_fn in OPS.items():
    for rl in (False,True):
        for rr in (False,True):
            for rres in (False,True):
                bijs = check_op_config(exs_p, op_fn, rl, rr, rres, base_bij)
                if bijs:
                    results.append((op_name, rl, rr, rres, bijs))
                    print(f'  {op_name} rl={rl} rr={rr} rres={rres}: {len(bijs)} bijs')
                    for b in bijs[:3]: print('   ', b)

print('\\n--- Checking * ops ---')
exs_s = by_op['*']
for op_name, op_fn in OPS.items():
    for rl in (False,True):
        for rr in (False,True):
            for rres in (False,True):
                bijs = check_op_config(exs_s, op_fn, rl, rr, rres, base_bij)
                if bijs:
                    print(f'  {op_name} rl={rl} rr={rr} rres={rres}: {len(bijs)} bijs')
                    for b in bijs[:3]: print('   ', b)
