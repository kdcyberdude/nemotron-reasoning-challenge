"""For each of the 17 solutions, find values that produce @@// answer via various ops."""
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

# Try MANY operators on question for each solution
EXTENDED_OPS = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "rsub": lambda a, b: b - a,
    "absdiff": lambda a, b: abs(a - b),
    "mul": lambda a, b: a * b,
    "div": lambda a, b: a // b if b else None,
    "mod": lambda a, b: a % b if b else None,
    "rdiv": lambda a, b: b // a if a else None,
    "rmod": lambda a, b: b % a if a else None,
    "add1": lambda a, b: a + b + 1,
    "addm1": lambda a, b: a + b - 1,
    "sub1": lambda a, b: a - b + 1,
    "subm1": lambda a, b: a - b - 1,
    "mul1": lambda a, b: a * b + 1,
    "mulm1": lambda a, b: a * b - 1,
    "pow": lambda a, b: a ** b if b < 10 else None,
    "rpow": lambda a, b: b ** a if a < 10 else None,
    "lvsq_p_rv": lambda a, b: a*a + b,
    "lvsq_m_rv": lambda a, b: a*a - b,
    "rvsq_p_lv": lambda a, b: b*b + a,
    "rvsq_m_lv": lambda a, b: b*b - a,
    "lvsq_mul_rv": lambda a, b: a*a*b,
    "rvsq_mul_lv": lambda a, b: b*b*a,
    "concat_lv_rv": lambda a, b: a*100+b,
    "concat_rv_lv": lambda a, b: b*100+a,
    "mul_p_lv": lambda a, b: a*b + a,
    "mul_p_rv": lambda a, b: a*b + b,
    "mul_m_lv": lambda a, b: a*b - a,
    "mul_m_rv": lambda a, b: a*b - b,
    "add_sq": lambda a, b: (a+b)**2,
    "sub_sq": lambda a, b: (a-b)**2,
    "absdiff_sq": lambda a, b: abs(a-b)**2,
    "add_mul10": lambda a, b: (a+b)*10,
    "mul_x_2": lambda a, b: a*b*2,
    "mul_div_2": lambda a, b: (a*b)//2,
    "double_a_p_b": lambda a, b: 2*a + b,
    "double_b_p_a": lambda a, b: 2*b + a,
    "swap_then_mul": lambda a, b: ((a%10)*10+a//10) * b,
    "lv_minus_one_x_rv": lambda a, b: (a-1)*b,
    "lv_x_rv_minus_one": lambda a, b: a*(b-1),
}

print(f"Found {len(solutions)} valid bijections")
for i, sol in enumerate(solutions):
    mapping = sol['mapping']; inv = {v:k for k,v in mapping.items()}
    # Try all op configs and transforms
    for sem_name, sem_fn in EXTENDED_OPS.items():
        for tr in TRANSFORMS:
            for sc in [None, '*']:
                rL, rR, rO = tr
                lv = decode(question[0:2], mapping, rL)
                rv = decode(question[3:5], mapping, rR)
                if lv is None or rv is None: continue
                try: raw = sem_fn(lv, rv)
                except: continue
                if raw is None: continue
                out = encode(raw, 4, inv, rO, sc)
                if out == answer_expected:
                    print(f"Sol{i+1}: {sem_name} tr={tr} sc={sc} lv={lv} rv={rv} raw={raw} -> {out}")
                    print(f"  Mapping: {mapping}")
                    print(f"  Minus: {sol['minus']}")
                    print(f"  Plus: {sol['plus']}")
