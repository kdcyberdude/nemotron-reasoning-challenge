"""Two-phase: enumerate '*'-chars first, then extend to all chars for '<'."""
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

star_examples = [(inp, out) for inp, out in examples if inp[2] == '*']
lt_examples = [(inp, out) for inp, out in examples if inp[2] == '<']

# star chars
star_chars = sorted({c for inp, out in star_examples for c in inp[0:2] + inp[3:5] + out})
lt_chars = sorted({c for inp, out in lt_examples for c in inp[0:2] + inp[3:5] + out})
other_chars = sorted(set(digit_chars) - set(star_chars))
print(f"Star chars: {star_chars} (count={len(star_chars)})")
print(f"LT chars: {lt_chars} (count={len(lt_chars)})")
print(f"Other chars (only in LT): {other_chars}")


def dec_dlist(s, mp, rev=False):
    ds = [mp[c] for c in s]
    if rev:
        ds = ds[::-1]
    v = 0
    for d in ds:
        v = v * 10 + d
    return v


def enc_padded(v, length, mp_inv, rev=False, sign=None):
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


def check_op_examples_partial(mp_partial, op_ex, rL, rR, rO, sem_name):
    """Returns True if all examples are valid OR have at least one unmapped char."""
    sem = SEMS[sem_name]
    mp_inv = {v: k for k, v in mp_partial.items()}
    for inp, out in op_ex:
        # Check all chars mapped
        if not all(c in mp_partial for c in inp[0:2] + inp[3:5] + out):
            return None  # incomplete
        lv = dec_dlist(inp[0:2], mp_partial, rL)
        rv = dec_dlist(inp[3:5], mp_partial, rR)
        raw = sem(lv, rv)
        sign = inp[2] if raw < 0 else None
        encoded = enc_padded(raw, len(out), mp_inv, rO, sign)
        if encoded != out:
            return False
    return True


t0 = time.time()
found_count = 0
solutions = []

# Phase 1: for each (rL_star, rR_star, rO_star, sem_star), enumerate assignments of star_chars.
total_perms = 0
for (rL_s, rR_s, rO_s) in TRANSFORMS:
    for sem_s in SEMS:
        # enumerate all P(10, 6) for star_chars
        for digits in permutations(range(10), len(star_chars)):
            total_perms += 1
            star_mp = dict(zip(star_chars, digits))
            # Verify all '*' examples
            ok = check_op_examples_partial(star_mp, star_examples, rL_s, rR_s, rO_s, sem_s)
            if ok is not True:
                continue
            # Phase 2: extend with other_chars and try '<' configs
            remaining_digits = [d for d in range(10) if d not in digits]
            for ext_perm in permutations(remaining_digits, len(other_chars)):
                full_mp = dict(star_mp)
                for c, d in zip(other_chars, ext_perm):
                    full_mp[c] = d
                # Try all '<' configs
                for (rL_l, rR_l, rO_l) in TRANSFORMS:
                    for sem_l in SEMS:
                        if check_op_examples_partial(full_mp, lt_examples, rL_l, rR_l, rO_l, sem_l) is True:
                            found_count += 1
                            sol = (
                                dict(full_mp),
                                (rL_s, rR_s, rO_s, sem_s),
                                (rL_l, rR_l, rO_l, sem_l),
                            )
                            solutions.append(sol)
                            if found_count <= 30:
                                print(f"\nSolution #{found_count}:")
                                print(f"  mp: {full_mp}")
                                print(f"  *: {sol[1]}")
                                print(f"  <: {sol[2]}")
                            if found_count >= 1000:
                                break
                    if found_count >= 1000:
                        break
                if found_count >= 1000:
                    break
            if found_count >= 1000:
                break
        if found_count >= 1000:
            break
    if found_count >= 1000:
        break

print(f"\nDone. {found_count} solutions in {time.time()-t0:.1f}s, partial trials={total_perms}", flush=True)

# Predict for question @@\&&
print("\n=== Question @@\\&& predictions ===")
preds = []
for sol in solutions[:1000]:
    mp, scfg, lcfg = sol
    # mapping is full
    inv = {v: k for k, v in mp.items()}
    # For question op '\', we don't know transform/sem. Try all 8x11.
    q_lv = "@@"
    q_rv = "&&"
    if not all(c in mp for c in q_lv + q_rv):
        continue
    for (rL, rR, rO) in TRANSFORMS:
        for sem_name, sem in SEMS.items():
            lv = dec_dlist(q_lv, mp, rL)
            rv = dec_dlist(q_rv, mp, rR)
            raw = sem(lv, rv)
            sign = '\\' if raw < 0 else None
            for ln in (1, 2, 3, 4):
                out = enc_padded(raw, ln, inv, rO, sign)
                if out is not None:
                    preds.append((out, sol, (rL, rR, rO, sem_name, ln)))

from collections import Counter
c = Counter([p[0] for p in preds])
print("Top predictions:")
for ans, n in c.most_common(20):
    print(f"  {ans!r}: {n}")
