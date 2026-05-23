"""Brute-force bijection + ops for 0625f633 - examine all hits."""
from itertools import permutations
from collections import defaultdict

examples = [
    (")'-\\^", "^$"),
    (":$+//", "@^"),
    ("()+$\\", "^'"),
    ("\\!+/(", "/'"),
]
question = "))*!("
answer_expected = "@@//"

all_syms = set()
for inp, out in examples:
    all_syms.update(inp); all_syms.update(out)
all_syms.update(question)
non_op_chars = set()
for inp, out in examples:
    non_op_chars.update(inp[0:2]); non_op_chars.update(inp[3:5]); non_op_chars.update(out)
non_op_chars.update(question[0:2]); non_op_chars.update(question[3:5])
non_op_list = sorted(non_op_chars)
print("Non-op chars:", non_op_list, "n=", len(non_op_list))

OPS = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "rsub": lambda a, b: b - a,
    "absdiff": lambda a, b: abs(a - b),
    "mul": lambda a, b: a * b,
    "div": lambda a, b: a // b if b else None,
    "mod": lambda a, b: a % b if b else None,
    "add1": lambda a, b: a + b + 1,
    "addm1": lambda a, b: a + b - 1,
    "sub1": lambda a, b: a - b + 1,
    "subm1": lambda a, b: a - b - 1,
    "mul1": lambda a, b: a * b + 1,
    "mulm1": lambda a, b: a * b - 1,
}
TRANSFORMS = [(False, False, False), (True, True, False), (False, True, False), (True, False, False), (False, False, True)]

def decode(s, mapping, rev=False):
    try:
        ds = [mapping[c] for c in s]
    except KeyError:
        return None
    if rev: ds = ds[::-1]
    n = 0
    for d in ds: n = n*10 + d
    return n

def encode(v, length, inv, rev=False, sign_char=None):
    if v is None: return None
    if v < 0:
        if not sign_char: return None
        s = str(-v)
        if len(s) > length-1: return None
        s = s.zfill(length-1)
        if rev: s = s[::-1]
        try: return sign_char + "".join(inv[int(d)] for d in s)
        except KeyError: return None
    s = str(v)
    if len(s) > length: return None
    s = s.zfill(length)
    if rev: s = s[::-1]
    try: return "".join(inv[int(d)] for d in s)
    except KeyError: return None

ex_by_op = defaultdict(list)
for inp, out in examples:
    ex_by_op[inp[2]].append((inp, out))

def check_op_config(op, ex_list, mapping, inv, sem, transform, sign_char):
    rL, rR, rO = transform
    for inp, out in ex_list:
        lv = decode(inp[0:2], mapping, rL)
        rv = decode(inp[3:5], mapping, rR)
        if lv is None or rv is None: return False
        try: raw = OPS[sem](lv, rv)
        except: return False
        if raw is None: return False
        s = encode(raw, len(out), inv, rO, sign_char)
        if s != out: return False
    return True

solutions = []
digits = list(range(10))
n = len(non_op_list)

count = 0
for perm in permutations(digits, n):
    count += 1
    mapping = dict(zip(non_op_list, perm))
    inv = {v: k for k, v in mapping.items()}

    minus_configs = []
    for sem in OPS:
        for tr in TRANSFORMS:
            for sc in [None, '-']:
                if check_op_config('-', ex_by_op['-'], mapping, inv, sem, tr, sc):
                    minus_configs.append((sem, tr, sc))
    if not minus_configs:
        continue

    plus_configs = []
    for sem in OPS:
        for tr in TRANSFORMS:
            for sc in [None, '+']:
                if check_op_config('+', ex_by_op['+'], mapping, inv, sem, tr, sc):
                    plus_configs.append((sem, tr, sc))
    if not plus_configs:
        continue

    solutions.append({'mapping': dict(mapping), 'minus': minus_configs, 'plus': plus_configs})

print(f"Total hits: {len(solutions)}")
for i, sol in enumerate(solutions):
    print(f"\n--- Solution {i+1} ---")
    print("Mapping:", sol['mapping'])
    print("Minus:", sol['minus'])
    print("Plus:", sol['plus'])
    # Show all possible answers for question with '*'
    print("Question answers:")
    mapping = sol['mapping']; inv = {v:k for k,v in mapping.items()}
    answers = set()
    for sem in OPS:
        for tr in TRANSFORMS:
            for sc in [None, '*']:
                rL, rR, rO = tr
                lv = decode(question[0:2], mapping, rL)
                rv = decode(question[3:5], mapping, rR)
                if lv is None or rv is None: continue
                try: raw = OPS[sem](lv, rv)
                except: continue
                if raw is None: continue
                for L in [2,3,4,5]:
                    out = encode(raw, L, inv, rO, sc)
                    if out:
                        answers.add((out, sem, tr, sc, L, lv, rv, raw))
    # Filter for the expected answer
    for ans in answers:
        if ans[0] == answer_expected:
            print("  MATCH:", ans)
    # Otherwise list a few
    print("  Some candidates:")
    for ans in list(answers)[:10]:
        print("  ", ans)
