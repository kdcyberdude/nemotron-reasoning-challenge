"""Fast solver: cache decoded values per perm."""
from itertools import permutations, product
from collections import defaultdict
import time

examples = [
    (")'-\\^", "^$"),
    (":$+//", "@^"),
    ("()+$\\", "^'"),
    ("\\!+/(", "/'"),
]
question = "))*!("
answer = "@@//"

non_op_chars = set()
for inp, out in examples:
    non_op_chars.update(inp[0:2]); non_op_chars.update(inp[3:5]); non_op_chars.update(out)
non_op_chars.update(question[0:2]); non_op_chars.update(question[3:5])
non_op_list = sorted(non_op_chars)
n = len(non_op_list)

ALL_TR = list(product([False, True], repeat=3))

OPS_LIST = [
    ('add', lambda a, b: a + b),
    ('sub', lambda a, b: a - b),
    ('rsub', lambda a, b: b - a),
    ('absdiff', lambda a, b: abs(a - b)),
    ('mul', lambda a, b: a * b),
    ('add1', lambda a, b: a + b + 1),
    ('addm1', lambda a, b: a + b - 1),
    ('sub1', lambda a, b: a - b + 1),
    ('subm1', lambda a, b: a - b - 1),
    ('mul1', lambda a, b: a * b + 1),
    ('mulm1', lambda a, b: a * b - 1),
]

ex_by_op = defaultdict(list)
for inp, out in examples:
    ex_by_op[inp[2]].append((inp, out))

# Pre-extract pieces
minus_ex = ex_by_op['-']
plus_ex = ex_by_op['+']

def encode_v(v, length, inv, rev, sign_char):
    if v is None: return None
    if v < 0:
        if not sign_char: return None
        s = str(-v)
        if len(s) > length - 1: return None
        s = s.zfill(length - 1)
        if rev: s = s[::-1]
        try: return sign_char + ''.join(inv[int(d)] for d in s)
        except KeyError: return None
    s = str(v)
    if len(s) > length: return None
    s = s.zfill(length)
    if rev: s = s[::-1]
    try: return ''.join(inv[int(d)] for d in s)
    except KeyError: return None

solutions = []
start = time.time()
ncount = 0
for perm in permutations(range(10), n):
    ncount += 1
    if ncount % 500000 == 0:
        print(f'{ncount} ({time.time()-start:.1f}s), sols={len(solutions)}')

    mp = dict(zip(non_op_list, perm))
    inv = {v: k for k, v in mp.items()}

    # Pre-compute decoded values for all examples
    # For each example, store lv at all rev settings and rv at all rev settings, and out
    def dec2(s, rev):
        d0, d1 = mp[s[0]], mp[s[1]]
        if rev: return d1 * 10 + d0
        return d0 * 10 + d1

    # Build cache per op
    # Minus check
    found_minus = False
    for sem_name, sem_fn in OPS_LIST:
        for tr in ALL_TR:
            rL, rR, rO = tr
            ok = True
            for inp, out in minus_ex:
                lv = dec2(inp[0:2], rL); rv = dec2(inp[3:5], rR)
                raw = sem_fn(lv, rv)
                s = encode_v(raw, len(out), inv, rO, None)
                if s != out:
                    s2 = encode_v(raw, len(out), inv, rO, '-')
                    if s2 != out:
                        ok = False; break
            if ok:
                found_minus = True; break
        if found_minus: break
    if not found_minus: continue

    found_plus = False
    for sem_name, sem_fn in OPS_LIST:
        for tr in ALL_TR:
            rL, rR, rO = tr
            ok = True
            for inp, out in plus_ex:
                lv = dec2(inp[0:2], rL); rv = dec2(inp[3:5], rR)
                raw = sem_fn(lv, rv)
                s = encode_v(raw, len(out), inv, rO, None)
                if s != out:
                    s2 = encode_v(raw, len(out), inv, rO, '+')
                    if s2 != out:
                        ok = False; break
            if ok:
                found_plus = True; break
        if found_plus: break
    if not found_plus: continue

    # Try '*' to produce answer
    for sem_name, sem_fn in OPS_LIST:
        for tr in ALL_TR:
            rL, rR, rO = tr
            lv = dec2(question[0:2], rL); rv = dec2(question[3:5], rR)
            raw = sem_fn(lv, rv)
            for sc in [None, '*']:
                out = encode_v(raw, 4, inv, rO, sc)
                if out == answer:
                    solutions.append({'map': dict(mp), 'star': (sem_name, tr, sc), 'lv': lv, 'rv': rv, 'raw': raw})

print(f'Done in {time.time()-start:.1f}s, total perms tested: {ncount}')
print(f'Solutions: {len(solutions)}')

seen = {}
for s in solutions:
    key = tuple(sorted(s['map'].items()))
    if key not in seen: seen[key] = []
    seen[key].append(s)
print(f'Unique mappings: {len(seen)}')

for key, items in seen.items():
    print()
    print('Map:', dict(key))
    for it in items[:20]:
        print('  STAR:', it['star'], 'lv=', it['lv'], 'rv=', it['rv'], 'raw=', it['raw'])
