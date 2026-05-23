"""Brute-force search for any (3-op combo, bijection) consistent with all 4 examples
AND producing the expected answer for the question."""
import json, sys
from itertools import permutations
sys.path.insert(0,'/home/kd/Desktop/proj/kaggle/nemotron')
import crypto_brute_fast as F

p = json.loads(open('/home/kd/Desktop/proj/kaggle/nemotron/dataset/problems/f7828fc1.jsonl').read())

OPS = dict(F._NP_OPS_LONG)
LETTERS = ['"', '$', '&', '/', '>', '@', ']', '^', '`', '{']

def to_num(s, m):
    return int(''.join(str(m[c]) for c in s))

def matches_one(op_fn, iv, ov, m, lzero=True):
    left, right = iv[:2], iv[3:]
    if lzero and m[left[0]] == 0: return False
    if lzero and m[right[0]] == 0: return False
    if lzero and len(ov) > 1 and m[ov[0]] == 0: return False
    try:
        a, b = to_num(left, m), to_num(right, m)
        r = op_fn(a, b)
        if r is None or r != int(r) or r < 0: return False
        r = int(r)
        e = to_num(ov, m)
        if r != e: return False
        if len(str(r)) != len(ov) and not (r == 0 and len(ov) == 1):
            return False
        return True
    except Exception:
        return False

# Build: per (op_name for each op_char), find list of valid bijection candidates
# We separate by op_char first to limit search
exs_by_op = {}
for e in p['examples']:
    op = e['input_value'][2]
    exs_by_op.setdefault(op, []).append(e)

# Strategy: iterate bijections (10!), then for each bij, check if there's a consistent op
# But 10! = 3.6M; that's tractable.

q = p['question']
gold = p['answer']

print(f"Q: {q!r} -> gold: {gold!r}")
print(f"OPS to try: {len(OPS)}")

# For each bijection, find compatible op for each op_char
ops_list = list(OPS.items())
import time
t0 = time.time()
results = []  # (bij, op_for_each_char, decoded_question)
count = 0
correct_ans_bijs = 0
wrong_ans_bijs = 0
for perm in permutations(range(10), 10):
    m = dict(zip(LETTERS, perm))
    count += 1
    # For each op_char find compatible ops
    op_assignments = {}
    ok = True
    for op_char, exs in exs_by_op.items():
        compat = []
        for op_name, fn in ops_list:
            if all(matches_one(fn, e['input_value'], e['output_value'], m) for e in exs):
                compat.append(op_name)
        if not compat:
            ok = False
            break
        op_assignments[op_char] = compat
    if not ok:
        continue
    # Now compute question answer for each op for q_op
    q_op = q[2]
    qchars = q[:2] + q[3:]
    # All q chars are in m since m is over all 10 letters
    for op_name in op_assignments[q_op]:
        fn = OPS[op_name]
        try:
            a, b = to_num(q[:2], m), to_num(q[3:], m)
            r = fn(a, b)
            if r is None or r != int(r) or r < 0: continue
            r = int(r)
            inv = {v:k for k,v in m.items()}
            rs = str(r)
            if all(int(d) in inv for d in rs):
                decoded = ''.join(inv[int(d)] for d in rs)
                if decoded == gold:
                    correct_ans_bijs += 1
                    if correct_ans_bijs <= 3:
                        print(f"\nCORRECT BIJ: {sorted(m.items())}")
                        print(f"  ops: {op_assignments}, q_op_choice: {op_name}")
                else:
                    wrong_ans_bijs += 1
        except:
            pass
    if count % 200000 == 0:
        print(f"checked {count}, correct={correct_ans_bijs}, wrong={wrong_ans_bijs}, t={time.time()-t0:.1f}s")
print(f"\nFinal: correct={correct_ans_bijs}, wrong={wrong_ans_bijs}, time={time.time()-t0:.1f}s")
