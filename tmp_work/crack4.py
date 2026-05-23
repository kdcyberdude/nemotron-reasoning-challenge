"""Brute force with drop_lz handling for outputs (no padding)."""
from itertools import permutations
import time

examples = [
    ("/:*:]", "]"),
    ("@]*]|", ")"),
    ("):<{$", "]${&"),
    (":'<{/", "|@''"),
]

digit_chars = sorted(['$', '&', "'", ')', '/', ':', '@', ']', '{', '|'])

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

TRANSFORMS = [(rL, rR, rO) for rL in (False, True) for rR in (False, True) for rO in (False, True)]


def dec(s, mp, rev=False):
    ds = [mp[c] for c in s]
    if rev:
        ds = ds[::-1]
    v = 0
    for d in ds:
        v = v * 10 + d
    return v


def enc_padded(v, length, mp_inv, rev=False, sign=None):
    """Pad to exactly length."""
    if v < 0:
        if sign and length > 1:
            pos = enc_padded(abs(v), length - 1, mp_inv, rev, None)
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


def enc_natural(v, mp_inv, rev=False, sign=None):
    """Natural length (no padding)."""
    if v < 0:
        if not sign:
            return None
        s = str(-v)
        if rev:
            s = s[::-1]
        try:
            return sign + "".join(mp_inv[int(d)] for d in s)
        except KeyError:
            return None
    s = str(v)
    if rev:
        s = s[::-1]
    try:
        return "".join(mp_inv[int(d)] for d in s)
    except KeyError:
        return None


def check_op_examples(mp, op_ex, rL, rR, rO, sem_name, use_natural):
    sem = SEMS[sem_name]
    mp_inv = {v: k for k, v in mp.items()}
    for inp, out in op_ex:
        lv = dec(inp[0:2], mp, rL)
        rv = dec(inp[3:5], mp, rR)
        raw = sem(lv, rv)
        sign = inp[2] if raw < 0 else None
        if use_natural:
            encoded = enc_natural(raw, mp_inv, rO, sign)
        else:
            encoded = enc_padded(raw, len(out), mp_inv, rO, sign)
        if encoded != out:
            return False
    return True


star_examples = [(inp, out) for inp, out in examples if inp[2] == '*']
lt_examples = [(inp, out) for inp, out in examples if inp[2] == '<']

t0 = time.time()
found_count = 0
solutions = []

count = 0
for perm in permutations(range(10)):
    count += 1
    if count % 200000 == 0:
        print(f"  {count} perms, {time.time()-t0:.1f}s, found={found_count}", flush=True)
    mp = {c: d for c, d in zip(digit_chars, perm)}

    star_ok = []
    for (rL, rR, rO) in TRANSFORMS:
        for sem_name in SEMS:
            for un in (False, True):
                if check_op_examples(mp, star_examples, rL, rR, rO, sem_name, un):
                    star_ok.append((rL, rR, rO, sem_name, un))
    if not star_ok:
        continue

    lt_ok = []
    for (rL, rR, rO) in TRANSFORMS:
        for sem_name in SEMS:
            for un in (False, True):
                if check_op_examples(mp, lt_examples, rL, rR, rO, sem_name, un):
                    lt_ok.append((rL, rR, rO, sem_name, un))
    if not lt_ok:
        continue

    found_count += 1
    solutions.append((dict(mp), star_ok, lt_ok))
    if found_count <= 20:
        print(f"\nSolution #{found_count}:")
        print(f"  mp: {mp}")
        print(f"  * configs: {star_ok[:5]}")
        print(f"  < configs: {lt_ok[:5]}")
    if found_count >= 100:
        print(f"...stopping at {found_count}")
        break

print(f"\nDone. Total perms checked: {count}, found {found_count} bijections in {time.time()-t0:.1f}s", flush=True)
