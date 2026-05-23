"""Joint search: find a single 10-letter bijection consistent with all 4 examples,
with one op per operator char."""
import json, sys
from itertools import permutations, product
sys.path.insert(0,'/home/kd/Desktop/proj/kaggle/nemotron')
import crypto_brute_fast as F

p = json.loads(open('/home/kd/Desktop/proj/kaggle/nemotron/dataset/problems/f7828fc1.jsonl').read())

NP_OPS = dict(F._NP_OPS_LONG)

LETTERS = ['"', '$', '&', '/', '>', '@', ']', '^', '`', '{']
# Operator chars: + - *

# For each operator, find allowed ops from per-example analysis
# Per example, find ops & partial bijections. Then propagate.

# Ops per operator (intersection across all examples for that operator)
# ex0: op='*' → ops include mul, ab_minus_b, ab_plus_b, etc.
# ex1: op='-' → many ops including 'sub'
# ex2: op='+' → concat_ab, concat_ba
# ex3: op='-' → many ops including 'sub'

# For '-' we need ops in intersection of ex1 and ex3.
# For '*' just ex0.
# For '+' just ex2.

def to_num(s, m):
    n = 0
    for c in s:
        n = n*10 + m[c]
    return n

def check_with(op_fn, iv, ov, m, lzero=True):
    left, right = iv[:2], iv[3:]
    if lzero and m[left[0]] == 0: return False
    if lzero and m[right[0]] == 0: return False
    if lzero and len(ov) > 1 and m[ov[0]] == 0: return False
    try:
        r = op_fn(to_num(left, m), to_num(right, m))
        if r is None or r != int(r): return False
        r = int(r)
        if r < 0: return False
        e = to_num(ov, m)
        if r != e: return False
        if len(str(r)) != len(ov) and not (r==0 and len(ov)==1):
            return False
        return True
    except Exception:
        return False

def get_chars(iv, ov, with_op=False):
    s = set(iv[:2] + iv[3:] + ov)
    if with_op: s.add(iv[2])
    return sorted(s)

# Per-op candidates (op_name, partial_bij for chars in example)
per_op = {}  # op_char → list of (op_name, list[(bij_for_chars, chars)])
for op_char, ops_to_try in [
    ('*', ['mul', 'a2_minus_b', 'a2_minus_b2', 'a2_plus_b2', 'ab_minus_a', 'ab_minus_b',
           'ab_plus_b', 'b2_minus_a', 'b2_plus_a', 'diff_sq', 'lcm', 'mul_minus_sum',
           'mul_plus_sum', 'pow2_a', 'pow2_b', 'prod_digits', 'sum_sq']),
    ('-', None),  # all ops
    ('+', ['concat_ab', 'concat_ba']),
]:
    examples = [e for e in p['examples'] if e['input_value'][2] == op_char]
    print(f"\nFinding ops for '{op_char}' ({len(examples)} examples)...")
    if ops_to_try is None:
        ops_to_try = list(NP_OPS.keys())
    valid_op_bijs = []  # list of (op_name, list of per-example bij dicts)
    for op_name in ops_to_try:
        fn = NP_OPS[op_name]
        # For each example, find all bijections (over the chars in that example) that match
        example_bijs = []
        ok = True
        for e in examples:
            iv, ov = e['input_value'], e['output_value']
            chars = get_chars(iv, ov)
            matches = []
            for perm in permutations(range(10), len(chars)):
                m = dict(zip(chars, perm))
                if check_with(fn, iv, ov, m):
                    matches.append(m)
            if not matches:
                ok = False
                break
            example_bijs.append((chars, matches))
        if ok:
            valid_op_bijs.append((op_name, example_bijs))
            print(f"  '{op_name}': {[len(m) for _, m in example_bijs]} matches per ex")
    per_op[op_char] = valid_op_bijs

# Now find joint: for each combo of (op for *, op for -, op for +),
# find a global bijection consistent across all examples
def merge_bij(b1, b2):
    out = dict(b1)
    used_vals = set(b1.values())
    for k, v in b2.items():
        if k in out:
            if out[k] != v: return None
        else:
            if v in used_vals: return None
            out[k] = v
            used_vals.add(v)
    return out

print("\n\n=== Joint search ===")
solutions = []
all_question_results = {}  # decoded_answer → list of (cfg, bij)
for star_op, star_bijs in per_op['*']:
    for minus_op, minus_bijs in per_op['-']:
        for plus_op, plus_bijs in per_op['+']:
            all_example_bijs = list(star_bijs) + list(minus_bijs) + list(plus_bijs)
            all_example_bijs.sort(key=lambda x: len(x[1]))

            def gen(idx, cur):
                if idx == len(all_example_bijs):
                    yield cur
                    return
                chars, matches = all_example_bijs[idx]
                for m in matches:
                    merged = merge_bij(cur, m)
                    if merged is not None:
                        yield from gen(idx+1, merged)

            for sol in gen(0, {}):
                solutions.append((star_op, minus_op, plus_op, sol))

print(f"\nFound {len(solutions)} joint solutions")
# Compute question answer for each
q = p['question']
print(f"\nQuestion: {q!r}, target answer: {p['answer']!r}")
from collections import Counter
ans_counter = Counter()
for star_op, minus_op, plus_op, m in solutions:
    op_char = q[2]
    op_name = {'*': star_op, '-': minus_op, '+': plus_op}.get(op_char)
    if op_name is None: continue
    fn = NP_OPS[op_name]
    qchars = set(q[:2] + q[3:])
    missing = [c for c in qchars if c not in m]
    if missing:
        used = set(m.values())
        free = [d for d in range(10) if d not in used]
        for combo in permutations(free, len(missing)):
            cm = {**m, **dict(zip(missing, combo))}
            try:
                a = to_num(q[:2], cm); b = to_num(q[3:], cm)
                r = fn(a, b)
                if r is None or r != int(r) or r < 0: continue
                r = int(r)
                inv = {v:k for k,v in cm.items()}
                rs = str(r)
                if all(int(d) in inv for d in rs):
                    decoded = ''.join(inv[int(d)] for d in rs)
                    ans_counter[(star_op, minus_op, plus_op, decoded)] += 1
            except Exception as e:
                pass
    else:
        a = to_num(q[:2], m); b = to_num(q[3:], m)
        try:
            r = fn(a, b)
        except:
            continue
        if r is None or r != int(r) or r < 0: continue
        r = int(r)
        inv = {v:k for k,v in m.items()}
        rs = str(r)
        if all(int(d) in inv for d in rs):
            decoded = ''.join(inv[int(d)] for d in rs)
            ans_counter[(star_op, minus_op, plus_op, decoded)] += 1

# Show
for (so, mo, po, dec), c in ans_counter.most_common():
    mark = ' <== EXPECTED' if dec == p['answer'] else ''
    print(f"  *={so} -={mo} +={po}: '{dec}' x{c}{mark}")
print(f"\nUnique answers: {len(set(d for *_,d in ans_counter.keys()))}")
ans_dist = Counter()
for (*_, d), c in ans_counter.items():
    ans_dist[d] += c
print('Answer distribution:')
for a, c in ans_dist.most_common():
    print(f"  {a!r}: {c}")
