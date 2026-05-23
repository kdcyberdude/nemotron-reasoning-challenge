"""Brute-force bijection finder for d73ef5bf."""
import json, itertools

p = json.loads(open('/home/kd/Desktop/proj/kaggle/nemotron/dataset/problems/d73ef5bf.jsonl').read())
print('Q:', repr(p['question']), 'A:', repr(p['answer']))
ex = p['examples']

# Value chars (10)
val_chars = ['$', "'", '(', ')', '/', '?', '\\', ']', '^', '|']
all_chars = sorted({c for e in ex for c in e['input_value']+e['output_value']} | set(p['question']))
print('all_chars:', all_chars)
op_chars = sorted({e['input_value'][2] for e in ex} | {p['question'][2]})
print('op_chars:', op_chars)

# Need per-op (operation_kind, rev_lv, rev_rv, rev_result)
# Common ops: add, sub, mul, abs_diff, mod, floordiv, concat (LV*100+RV), concat_rev (RV*100+LV), ...
def op_add(a,b): return a+b
def op_sub(a,b): return a-b
def op_mul(a,b): return a*b
def op_div(a,b): return a//b if b else None
def op_mod(a,b): return a%b if b else None
def op_abs_diff(a,b): return abs(a-b)
def op_concat(a,b): return a*100+b  # a is 2-digit (or 1)
def op_concat_rev(a,b): return b*100+a
def op_sum_dig(a,b):
    # sum of digits combined?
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
def op_abs_b_minus_a(a,b): return abs(b-a)
def op_a_sq(a,b): return a*a
def op_b_sq(a,b): return b*b

OPS = {
    'add':op_add, 'sub':op_sub, 'mul':op_mul, 'div':op_div, 'mod':op_mod,
    'abs_diff':op_abs_diff, 'concat':op_concat, 'concat_rev':op_concat_rev,
    'sum_dig':op_sum_dig, 'pow':op_pow, 'xor':op_xor, 'or':op_or, 'and':op_and,
    'max':op_max, 'min':op_min, 'diff_sq':op_diff_sq, 'sum_sq':op_sum_sq,
    'prod_sum':op_prod_sum, 'b_minus_a':op_b_minus_a, 'abs_bma':op_abs_b_minus_a,
    'a_sq':op_a_sq, 'b_sq':op_b_sq,
}

# Try: for each op, search for a configuration (kind, transform) that fits
# the examples for that operator, modulo a global bijection.
# Strategy: enumerate a partial bijection and for each example check consistency.

# But 10 chars = 10! permutations = 3.6M. Need to prune.
# Strategy: for each example, given an (op, transform) try all bijections per example,
# then intersect.

def apply_transform(lv_s, rv_s, res_s, rev_lv, rev_rv, rev_res):
    return (lv_s[::-1] if rev_lv else lv_s,
            rv_s[::-1] if rev_rv else rv_s,
            res_s[::-1] if rev_res else res_s)

# Build mapping candidates for an example given op and transform
def candidates_for_example(lv, rv, res, op_fn, rev_lv, rev_rv, rev_res):
    """Generate partial bijections {char: digit} consistent with this example."""
    LV, RV, RES = apply_transform(lv, rv, res, rev_lv, rev_rv, rev_res)
    chars_lv = list(LV); chars_rv = list(RV); chars_res = list(RES)
    all_e = list(set(chars_lv+chars_rv+chars_res))
    # Brute: try all assignments of digits to chars in this example
    # if too many, skip
    if len(all_e) > 7:
        return None
    out = []
    for perm in itertools.permutations(range(10), len(all_e)):
        bij = dict(zip(all_e, perm))
        try:
            a = int(''.join(str(bij[c]) for c in chars_lv))
            b = int(''.join(str(bij[c]) for c in chars_rv))
        except:
            continue
        v = op_fn(a,b)
        if v is None or v<0: continue
        s = str(v)
        # pad to expected length?
        # we don't know padding, just compare
        # try padded to len(RES)
        expected = ''.join(str(bij[c]) for c in chars_res)
        if s == expected:
            out.append(dict(bij))
        elif s.zfill(len(chars_res)) == expected:
            out.append(dict(bij))
    return out

# For each operator class, try all (op_fn, rev_lv, rev_rv, rev_res)
# and find consistent bijections across all examples of that op
from collections import defaultdict
by_op = defaultdict(list)
for e in ex:
    by_op[e['input_value'][2]].append(e)

# For each op in examples, search for valid configs
for op_char, exs in by_op.items():
    print(f'\\nOP {op_char!r}: {len(exs)} examples')
    found_any = False
    for op_name, op_fn in OPS.items():
        for rl in (False,True):
            for rr in (False,True):
                for rres in (False,True):
                    # find bijections per example
                    cand_sets = []
                    fail = False
                    for e in exs:
                        cs = candidates_for_example(e['input_value'][:2], e['input_value'][3:], e['output_value'], op_fn, rl, rr, rres)
                        if cs is None or len(cs)==0:
                            fail=True; break
                        cand_sets.append(cs)
                    if fail: continue
                    # intersect: find a global bij consistent across all
                    # convert to merged tuples
                    valid = []
                    for bij1 in cand_sets[0]:
                        for bijN in itertools.product(*cand_sets[1:]):
                            merged = dict(bij1)
                            ok = True
                            for b in bijN:
                                for k,v in b.items():
                                    if k in merged and merged[k]!=v:
                                        ok=False; break
                                    merged[k]=v
                                if not ok: break
                            if ok:
                                # ensure bijection (unique values)
                                if len(set(merged.values()))==len(merged):
                                    valid.append(merged)
                    if valid:
                        found_any = True
                        print(f'  {op_name} rl={rl} rr={rr} rres={rres}: {len(valid)} configs')
                        if len(valid)<=3:
                            for v in valid[:3]:
                                print('   ', v)
                        if len(valid)>=1 and len(exs)>=2:
                            break  # just show one
            if found_any: break
        if found_any: break
