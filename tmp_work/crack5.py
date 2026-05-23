"""Smart constraint-based search:
For each (transform, semantic) combination per op, build linear constraints.

Examples:
  /:*:] -> ]      ; LV='/:', OP='*', RV=':]', OUT=']' (1 char)
  @]*]| -> )      ; LV='@]', OP='*', RV=']|', OUT=')' (1 char)
  ):<{$ -> ]${&   ; LV='):', OP='<', RV='{$', OUT=']${&' (4 chars)
  :'<{/ -> |@''   ; LV=":'", OP='<', RV='{/', OUT="|@''" (4 chars)

For each (op, transform, sem), enumerate small unknowns.

Idea: For '*' examples giving 1-char output, the product must be 0-9.
That severely constraints the digits of LV/RV for both '*' examples.

For (rL=F, rR=F, rO=F), product = lv * rv. For 1-char output, lv*rv <= 9.
So lv*rv ≤ 9 means very small. Like {0,1,2,3} * {0,1,2,3}.
"""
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


def verify_full(mp, ops_cfg):
    """Verify all 4 examples against given mp and per-op cfg."""
    mp_inv = {v: k for k, v in mp.items()}
    for inp, out in examples:
        op = inp[2]
        cfg = ops_cfg.get(op)
        if cfg is None:
            return False
        rL, rR, rO, sem_name = cfg
        sem = SEMS[sem_name]
        lv = dec_dlist(inp[0:2], mp, rL)
        rv = dec_dlist(inp[3:5], mp, rR)
        raw = sem(lv, rv)
        sign = op if raw < 0 else None
        encoded = enc_padded(raw, len(out), mp_inv, rO, sign)
        if encoded != out:
            return False
    return True


# Pin some characters from question. We have 10 chars to map -> exactly 10 digits.
# Brute force smarter: build per-example digit usage and partial mapping.

# Each example: 2-digit LV * 2-digit RV. Result has fixed length.
# Let's try to symbolically search.

# Strategy: for each (rL, rR, rO, sem) per op, treat unknowns as constraint system.
# That's brutal. Instead, let me try a faster Python:

import numpy as np
from itertools import permutations as perms

# Pre-compute for each example, the chars at each position.
ex_info = []
for inp, out in examples:
    ex_info.append({
        "lv0": inp[0], "lv1": inp[1], "op": inp[2], "rv0": inp[3], "rv1": inp[4],
        "out": out, "out_chars": list(out),
    })

print("Examples breakdown:")
for e in ex_info:
    print(f"  LV[0]={e['lv0']!r} LV[1]={e['lv1']!r}  OP={e['op']!r}  RV[0]={e['rv0']!r} RV[1]={e['rv1']!r}  OUT={e['out']!r}")

# 10 chars, 10 digits. Let's just go brute force with the optimization that
# once we set the digit mapping, we can quickly check each (op, transform, sem) config.

# Optimize: pre-compute for each example, a dict of char to (positions, sign).
# Then once we have the mapping, decode and check.

# More aggressive: For '*' examples giving 1-char outputs, severely limited combos.
# For each transform & sem of '*':
#   The two LV digits and two RV digits must produce result in [0..9] then map back to OUT char.

# Let me write a focused search that enumerates only the '*'-involved chars first.
star_chars = set()
for inp, out in examples:
    if inp[2] == '*':
        for c in inp[0:2] + inp[3:5] + out:
            star_chars.add(c)
print(f"\nStar chars: {sorted(star_chars)}")
lt_chars = set()
for inp, out in examples:
    if inp[2] == '<':
        for c in inp[0:2] + inp[3:5] + out:
            lt_chars.add(c)
print(f"LT chars: {sorted(lt_chars)}")
print(f"Overlap: {sorted(star_chars & lt_chars)}")
print(f"Star only: {sorted(star_chars - lt_chars)}")
print(f"LT only: {sorted(lt_chars - star_chars)}")
