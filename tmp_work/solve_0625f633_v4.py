"""For each of the 17 solutions, find values that encode to @@//."""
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

non_op_chars = set()
for inp, out in examples:
    non_op_chars.update(inp[0:2]); non_op_chars.update(inp[3:5]); non_op_chars.update(out)
non_op_chars.update(question[0:2]); non_op_chars.update(question[3:5])
non_op_list = sorted(non_op_chars)

OPS = {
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
TRANSFORMS = [(False, False, False), (True, True, False), (False, True, False), (True, False, False), (False, False, True)]

def decode(s, mapping, rev=False):
    try: ds = [mapping[c] for c in s]
    except KeyError: return None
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
for perm in permutations(digits, n):
    mapping = dict(zip(non_op_list, perm))
    inv = {v: k for k, v in mapping.items()}
    minus_configs = []
    for sem in OPS:
        for tr in TRANSFORMS:
            for sc in [None, '-']:
                if check_op_config('-', ex_by_op['-'], mapping, inv, sem, tr, sc):
                    minus_configs.append((sem, tr, sc))
    if not minus_configs: continue
    plus_configs = []
    for sem in OPS:
        for tr in TRANSFORMS:
            for sc in [None, '+']:
                if check_op_config('+', ex_by_op['+'], mapping, inv, sem, tr, sc):
                    plus_configs.append((sem, tr, sc))
    if not plus_configs: continue
    solutions.append({'mapping': dict(mapping), 'minus': minus_configs, 'plus': plus_configs})

print(f"Total hits: {len(solutions)}")
# For each solution, compute what value encodes to @@//
for i, sol in enumerate(solutions):
    mapping = sol['mapping']; inv = {v:k for k,v in mapping.items()}
    if not all(c in mapping for c in "@/"):
        continue
    d_at = mapping['@']; d_slash = mapping['/']
    v1 = d_at * 1000 + d_at * 100 + d_slash * 10 + d_slash
    v2 = d_slash * 1000 + d_slash * 100 + d_at * 10 + d_at
    paren = mapping[')']; bang = mapping['!']; lparen = mapping['(']
    print(f"\n--- Sol{i+1}: @={d_at} /={d_slash} != {bang} (= {lparen} )= {paren}")
    print(f"  target encoding: {v1} (no rev) or {v2} (rev)")
    print(f"  )) = {paren*10+paren}, !( = {bang*10+lparen}, (! = {lparen*10+bang}")

    for rR in [False, True]:
        for rO in [False, True]:
            lv = paren * 10 + paren
            rv = lparen * 10 + bang if rR else bang * 10 + lparen
            vmatch = v2 if rO else v1
            for sem_name, sem_fn in OPS.items():
                try:
                    r = sem_fn(lv, rv)
                    if r == vmatch:
                        print(f"  MATCH: lv={lv} rv={rv} sem={sem_name} rR={rR} rO={rO} = {vmatch}")
                except: pass
