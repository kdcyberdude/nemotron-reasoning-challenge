import json, sys
from itertools import permutations
sys.path.insert(0,'/home/kd/Desktop/proj/kaggle/nemotron')
import crypto_brute_fast as F

p = json.loads(open('/home/kd/Desktop/proj/kaggle/nemotron/dataset/problems/f7828fc1.jsonl').read())

ALL_OPS = list(F._NP_OPS_LONG)

def to_num(s, m):
    n = 0
    for c in s:
        n = n*10 + m[c]
    return n

def find_ops(iv, ov, lzero=True):
    """Per-example matches: list of (op_name, bij dict)."""
    left = iv[:2]; right = iv[3:]; out = ov
    chars = sorted(set(left + right + out))
    n = len(chars)
    matches = []
    for op_name, fn in ALL_OPS:
        for perm in permutations(range(10), n):
            m = dict(zip(chars, perm))
            if lzero and m[left[0]] == 0:
                continue
            if lzero and m[right[0]] == 0:
                continue
            if lzero and len(out) > 1 and m[out[0]] == 0:
                continue
            try:
                a = to_num(left, m); b = to_num(right, m)
                r = fn(a, b)
                if r is None: continue
                r = int(r) if r == int(r) else None
                if r is None or r < 0: continue
                e = to_num(out, m)
                if r == e:
                    if len(str(r)) != len(out) and not (r == 0 and len(out) == 1):
                        continue
                    matches.append((op_name, m))
            except Exception:
                continue
    return matches

for i, e in enumerate(p['examples']):
    print(f"\nex{i}: {e['input_value']!r} -> {e['output_value']!r}")
    matches = find_ops(e['input_value'], e['output_value'])
    op_set = set(om for om,_ in matches)
    print(f"  ops ({len(op_set)}):", sorted(op_set))
    print(f"  total matches: {len(matches)}")
