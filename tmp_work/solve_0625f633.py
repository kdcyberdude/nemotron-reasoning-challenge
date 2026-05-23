"""Brute-force bijection + ops for 0625f633."""
from itertools import permutations

examples = [
    (")'-\\^", "^$"),
    (":$+//", "@^"),
    ("()+$\\", "^'"),
    ("\\!+/(", "/'"),
]
question = "))*!("
answer_expected = "@@//"

# Collect all symbols
all_syms = set()
for inp, out in examples:
    all_syms.update(inp)
    all_syms.update(out)
all_syms.update(question)
print("All syms:", sorted(all_syms), "count:", len(all_syms))

# Symbols used in arithmetic - inputs are LV/OP/RV, OP at position 2
op_chars = set()
non_op_chars = set()
for inp, out in examples:
    op_chars.add(inp[2])
    non_op_chars.update(inp[0:2])
    non_op_chars.update(inp[3:5])
    non_op_chars.update(out)
non_op_chars.update(question[0:2])
non_op_chars.update(question[3:5])
print("Op chars:", op_chars)
print("Non-op chars:", sorted(non_op_chars), "count:", len(non_op_chars))

# Define ops and transforms
def make_ops():
    return {
        "add": lambda a, b: a + b,
        "sub": lambda a, b: a - b,
        "rsub": lambda a, b: b - a,
        "absdiff": lambda a, b: abs(a - b),
        "mul": lambda a, b: a * b,
        "add1": lambda a, b: a + b + 1,
        "addm1": lambda a, b: a + b - 1,
        "sub1": lambda a, b: a - b + 1,
        "subm1": lambda a, b: a - b - 1,
        "mul1": lambda a, b: a * b + 1,
        "mulm1": lambda a, b: a * b - 1,
    }

OPS = make_ops()
TRANSFORMS = [(False, False, False), (True, True, False), (False, True, False), (False, False, True)]

def decode(s, mapping, rev=False):
    try:
        ds = [mapping[c] for c in s]
    except KeyError:
        return None
    if rev:
        ds = ds[::-1]
    n = 0
    for d in ds:
        n = n * 10 + d
    return n

def encode(v, length, inv, rev=False, sign_char=None):
    if v is None:
        return None
    if v < 0:
        if not sign_char:
            return None
        s = str(-v)
        if len(s) > length - 1:
            return None
        s = s.zfill(length - 1)
        if rev:
            s = s[::-1]
        try:
            return sign_char + "".join(inv[int(d)] for d in s)
        except KeyError:
            return None
    s = str(v)
    if len(s) > length:
        return None
    s = s.zfill(length)
    if rev:
        s = s[::-1]
    try:
        return "".join(inv[int(d)] for d in s)
    except KeyError:
        return None

# Strategy: build constraints by trying op/transform combos and digit assignments
# Non-op chars: need to assign distinct digits 0-9.
non_op_list = sorted(non_op_chars)
print("Will permute over:", non_op_list)

# Group examples by op
from collections import defaultdict
ex_by_op = defaultdict(list)
for inp, out in examples:
    ex_by_op[inp[2]].append((inp, out))
print("Examples by op:", dict(ex_by_op))

# For each digit permutation of non_op chars (10 chars -> 10!), try.
# But we have many chars maybe < 10. Let's see.
# Non-op chars: from inputs LV/RV + outputs. Let's collect.

# We'll do CSP: for each op, try every (op_sem, transform, sign_handling), and for each
# partial assignment build constraints.

# Simpler: enumerate digit assignments to non_op chars (10 choose len * perms).
# len(non_op_list) might be ~9-10. 10! = 3.6M; for each we test 4 examples quickly.

from math import factorial
n = len(non_op_list)
print(f"n={n}, perms = up to {factorial(10)//factorial(10-n) if n<=10 else 'too many'}")

# For each operator we need (op_sem, transform).
# Different ops in examples: '-', '+', '+', '+' -> {'-', '+'}. Question op '*' unseen.
# So we crack '-' and '+' from examples, then try all 11 sems for '*' on question.

# Operators we need to determine: '-' (1 example), '+' (3 examples), '*' (question, no examples)

# For each digit permutation, try all (op_sem, transform) combos for - and +.
# Track sign_char usage too.

best = None
from itertools import product as iproduct

results = []

# Sample first 1000 perms? No, let's iterate properly with pruning.
# For efficiency: iterate perms; for each, find configs for '-' and '+' that match all examples.

# Pre-compute example chars per op
op_to_examples = {op: ex_by_op[op] for op in ex_by_op}

def check_op_config(op, ex_list, mapping, inv, sem, transform, sign_char):
    rL, rR, rO = transform
    for inp, out in ex_list:
        lv = decode(inp[0:2], mapping, rL)
        rv = decode(inp[3:5], mapping, rR)
        if lv is None or rv is None:
            return False
        raw = OPS[sem](lv, rv)
        # encode raw with length = len(out)
        s = encode(raw, len(out), inv, rO, sign_char)
        if s != out:
            return False
    return True

# Iterate
count = 0
hits = 0
from itertools import permutations

# Try all permutations of digits 0-9 of size n
digits = list(range(10))

# To prune fast, first crack '-' (1 example) for each perm, then check '+'.
# But 10P9 = 3.6M perms is OK.

# Allowed sign chars: op_char itself
solutions = []

for perm in permutations(digits, n):
    count += 1
    if count % 500000 == 0:
        print(f"Progress: {count} perms tested, hits={hits}")
    mapping = dict(zip(non_op_list, perm))
    inv = {v: k for k, v in mapping.items()}
    # Need inv to be a function (bijection only if we don't reuse digits - which we don't since perm)
    # But inv only covers digits that map to chars. For encoding we may need all 10 digits;
    # missing digits = encoding fails -> filtered.

    # Try '-' configs
    if '-' in ex_by_op:
        minus_configs = []
        for sem in OPS:
            for tr in TRANSFORMS:
                for sc in [None, '-']:
                    if check_op_config('-', ex_by_op['-'], mapping, inv, sem, tr, sc):
                        minus_configs.append((sem, tr, sc))
        if not minus_configs:
            continue
    else:
        minus_configs = [None]

    if '+' in ex_by_op:
        plus_configs = []
        for sem in OPS:
            for tr in TRANSFORMS:
                for sc in [None, '+']:
                    if check_op_config('+', ex_by_op['+'], mapping, inv, sem, tr, sc):
                        plus_configs.append((sem, tr, sc))
        if not plus_configs:
            continue
    else:
        plus_configs = [None]

    hits += 1
    # Found a mapping that satisfies. Now try '*' on question with all sems, see if it gives expected answer.
    # We DON'T know answer in solver, but here we'll log all (mapping, configs) that yield the expected answer.
    q_lv, q_rv = question[0:2], question[3:5]
    for sem in OPS:
        for tr in TRANSFORMS:
            for sc in [None, '*']:
                rL, rR, rO = tr
                lv = decode(q_lv, mapping, rL)
                rv = decode(q_rv, mapping, rR)
                if lv is None or rv is None:
                    continue
                raw = OPS[sem](lv, rv)
                # try answer length
                out = encode(raw, len(answer_expected), inv, rO, sc)
                if out == answer_expected:
                    solutions.append({
                        'mapping': dict(mapping),
                        'minus': minus_configs,
                        'plus': plus_configs,
                        'star_cfg': (sem, tr, sc),
                    })
                    if len(solutions) >= 3:
                        break
            if len(solutions) >= 3:
                break
        if len(solutions) >= 3:
            break
    if len(solutions) >= 3:
        break

print(f"Total perms tried: {count}, hits: {hits}, solutions matching answer: {len(solutions)}")
for sol in solutions[:5]:
    print(sol)
