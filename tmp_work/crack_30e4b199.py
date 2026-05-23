"""Crack the bijection for puzzle 30e4b199."""
from itertools import permutations

examples = [
    ("/:*:]", "]"),
    ("@]*]|", ")"),
    ("):<{$", "]${&"),
    (":'<{/", "|@''"),
]

# Question: @@\&&
# Symbols in examples + question
non_digit_symbols = set()
for inp, out in examples:
    for c in inp + out:
        non_digit_symbols.add(c)
non_digit_symbols.add('\\')  # question operator

# Operators: '*' and '<' in examples, '\' in question
ops = {'*', '<', '\\'}
digit_symbols = non_digit_symbols - ops
print(f"All symbols: {non_digit_symbols}")
print(f"Operator symbols: {ops}")
print(f"Digit symbols: {digit_symbols} (count={len(digit_symbols)})")


def dec(s, mp, rev=False):
    try:
        ds = [mp[c] for c in s]
    except KeyError:
        return None
    if rev:
        ds = ds[::-1]
    v = 0
    for d in ds:
        v = v * 10 + d
    return v


def enc(v, length, mp_inv, rev=False, sign=None):
    if v is None:
        return None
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
TRANSFORMS = [(False, False, False), (True, True, False), (False, True, False), (False, False, True),
              (True, False, False), (False, True, True), (True, False, True), (True, True, True)]


def evaluate(mp, op, rL, rR, rO, sem_name):
    """Check if all examples with this op match."""
    sem = SEMS[sem_name]
    mp_inv = {v: k for k, v in mp.items()}
    for inp, out in examples:
        if inp[2] != op:
            continue
        lv = dec(inp[0:2], mp, rL)
        rv = dec(inp[3:5], mp, rR)
        if lv is None or rv is None:
            return False
        raw = sem(lv, rv)
        sign = op if raw < 0 else None
        encoded = enc(raw, len(out), mp_inv, rO, sign)
        if encoded != out:
            return False
    return True


# We have 9 unique digit symbols (need bijection to 10 digits). Let's count again.
print(f"\nDigit symbols list: {sorted(digit_symbols)}")
# Symbols: /, :, ], @, |, ), {, $, &, ', and \ is also non-op... wait '\' is op.

# Let's enumerate
all_chars = set()
for inp, out in examples:
    for c in inp:
        all_chars.add(c)
    for c in out:
        all_chars.add(c)
all_chars.add('\\')  # from question
# Question chars
for c in "@@\\&&":
    all_chars.add(c)
print(f"\nAll chars (raw): {sorted(all_chars)}")
# Ops are characters at position 2 of inputs + the op in question
ops_seen = {ex[0][2] for ex in examples} | {'\\'}
print(f"Ops: {ops_seen}")
digit_chars = all_chars - ops_seen
print(f"Digit chars: {sorted(digit_chars)} (count={len(digit_chars)})")
