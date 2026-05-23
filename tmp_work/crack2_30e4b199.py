"""Brute force the bijection."""
from itertools import permutations
import time

examples = [
    ("/:*:]", "]"),
    ("@]*]|", ")"),
    ("):<{$", "]${&"),
    (":'<{/", "|@''"),
]

digit_chars = sorted(['$', '&', "'", ')', '/', ':', '@', ']', '{', '|'])
print(f"Digit chars: {digit_chars}")

SEMS = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "rsub": lambda a, b: b - a,
    "abs": lambda a, b: abs(a - b),
    "mul": lambda a, b: a * b,
    "add+1": lambda a, b: a + b + 1,
    "add-1": lambda a, b: a + b - 1,
    "sub+1": lambda a, b: a - b + 1,
    "sub-1": lambda a, b: a - b - 1,
    "mul+1": lambda a, b: a * b + 1,
    "mul-1": lambda a, b: a * b - 1,
}
TRANSFORMS = [(False, False, False), (True, False, False), (False, True, False), (False, False, True),
              (True, True, False), (True, False, True), (False, True, True), (True, True, True)]


def dec(s, mp, rev=False):
    ds = [mp[c] for c in s]
    if rev:
        ds = ds[::-1]
    v = 0
    for d in ds:
        v = v * 10 + d
    return v


def enc(v, length, mp_inv, rev=False, sign=None):
    if v < 0:
        if sign and length > 1:
            pos = enc(abs(v), length - 1, mp_inv, rev, None)
            if pos is not None:
                return sign + pos
        return None
    s = str(v)
    if len(s) > length:
        return None
    s = s.zfill(length)
    if rev:
        s = s[::-1]
    try:
        return "".join(mp_inv[int(d)] for d in s)
    except KeyError:
        return None


# Try to find bijection that explains all 4 examples
# Each operator can independently have transforms+sem.
ops_in_examples = {'*', '<'}

t0 = time.time()
found_count = 0
solutions = []

# To accelerate: examine '*' examples first.
star_examples = [(inp, out) for inp, out in examples if inp[2] == '*']
lt_examples = [(inp, out) for inp, out in examples if inp[2] == '<']

# Helper: given (mp, op, transforms, sem), check examples
def check_op_examples(mp, op_ex, rL, rR, rO, sem_name):
    sem = SEMS[sem_name]
    mp_inv = {v: k for k, v in mp.items()}
    for inp, out in op_ex:
        lv = dec(inp[0:2], mp, rL)
        rv = dec(inp[3:5], mp, rR)
        raw = sem(lv, rv)
        sign = inp[2] if raw < 0 else None
        encoded = enc(raw, len(out), mp_inv, rO, sign)
        if encoded != out:
            return False
    return True


count = 0
for perm in permutations(range(10)):
    count += 1
    if count % 200000 == 0:
        print(f"  {count} perms, {time.time()-t0:.1f}s, found={found_count}")
    mp = {c: d for c, d in zip(digit_chars, perm)}

    # Try '*' op transforms x semantics
    star_ok_configs = []
    for (rL, rR, rO) in TRANSFORMS:
        for sem_name in SEMS:
            if check_op_examples(mp, star_examples, rL, rR, rO, sem_name):
                star_ok_configs.append((rL, rR, rO, sem_name))
    if not star_ok_configs:
        continue
    # Try '<' op transforms
    lt_ok_configs = []
    for (rL, rR, rO) in TRANSFORMS:
        for sem_name in SEMS:
            if check_op_examples(mp, lt_examples, rL, rR, rO, sem_name):
                lt_ok_configs.append((rL, rR, rO, sem_name))
    if not lt_ok_configs:
        continue
    # Found!
    found_count += 1
    solutions.append((mp, star_ok_configs, lt_ok_configs))
    if found_count <= 5:
        print(f"\nSolution #{found_count}:")
        print(f"  mp: {mp}")
        print(f"  * configs: {star_ok_configs}")
        print(f"  < configs: {lt_ok_configs}")
    if found_count >= 50:
        print(f"...stopping at {found_count}")
        break

print(f"\nDone. Total perms checked: {count}, found {found_count} bijections in {time.time()-t0:.1f}s")
if solutions:
    print("\nFirst solution full details:")
    mp, sc, lc = solutions[0]
    print(f"  mp = {mp}")
    print(f"  * sem options: {sc}")
    print(f"  < sem options: {lc}")
