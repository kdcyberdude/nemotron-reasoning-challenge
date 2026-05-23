"""Crack the bijection for puzzle 1a493b13."""
import itertools, json

OP_FUNCS = {
    "add": lambda a,b: a+b, "sub": lambda a,b: a-b, "rev_sub": lambda a,b: b-a,
    "abs_diff": lambda a,b: abs(a-b), "mul": lambda a,b: a*b,
    "add+1": lambda a,b: a+b+1, "add-1": lambda a,b: a+b-1,
    "sub+1": lambda a,b: a-b+1, "sub-1": lambda a,b: a-b-1,
    "mul+1": lambda a,b: a*b+1, "mul-1": lambda a,b: a*b-1,
}

# (rL, rR, rO) transforms
TRANSFORMS = [(False,False,False), (True,True,False), (False,True,False), (False,False,True),
              (True,False,False), (False,True,True), (True,False,True), (True,True,True)]

EXAMPLES = [
    ("//+]]", "@@"),
    ("$]+@%", ":^"),
    ("^:+^}", "%}:"),
    ("%]+\"/", ">@"),
    ("%^*/]", "$^:"),
]
QUESTION = "@^-@:"
ANSWER = "-]"

# Gather all symbols (input + output)
syms = set()
for inp, out in EXAMPLES:
    syms.update(inp)
    syms.update(out)
syms.update(QUESTION)
syms.update(ANSWER)
# '-' is an op, not a symbol-digit
op_chars = {"+", "-", "*"}
sym_chars = sorted(syms - op_chars)
print("Symbol chars:", sym_chars, "count:", len(sym_chars))


def decode_2c(s, mp, rev):
    try:
        ds = [mp[c] for c in s]
    except KeyError:
        return None
    if rev: ds = ds[::-1]
    return ds[0]*10 + ds[1]


def encode(v, length, mp_inv, rev):
    if v is None or v < 0: return None
    s = str(v)
    if len(s) > length: return None
    s = s.zfill(length)
    if rev: s = s[::-1]
    try:
        return "".join(mp_inv[int(d)] for d in s)
    except KeyError:
        return None


def check_assignment(mp, op_to_cfg):
    """op_to_cfg: dict op -> (rL, rR, rO, sem). Returns True if all examples match."""
    mp_inv = {v: k for k, v in mp.items()}
    for inp, out in EXAMPLES:
        op = inp[2]
        if op not in op_to_cfg: return False
        rL, rR, rO, sem = op_to_cfg[op]
        lv = decode_2c(inp[0:2], mp, rL)
        rv = decode_2c(inp[3:5], mp, rR)
        if lv is None or rv is None: return False
        raw = OP_FUNCS[sem](lv, rv)
        enc = encode(raw, len(out), mp_inv, rO)
        if enc != out: return False
    return True


# Strategy: pick symbols appearing in examples, try all bijections via constraint propagation.
# Use partial assignments by iterating per-example.
# But there are up to 14+ symbols, 10 digits -> bijection size = P(10, k) huge.
# Use smarter approach: try op semantics + transforms, then solve per puzzle as constraint problem.

# Symbols in examples only (excluding ops):
ex_syms = set()
for inp, out in EXAMPLES:
    ex_syms.update(c for c in inp if c not in op_chars)
    ex_syms.update(out)
ex_syms = sorted(ex_syms)
print("Example symbols:", ex_syms, "count:", len(ex_syms))


def solve_constraint(op_cfg_plus, op_cfg_mul):
    """Given op semantics+transforms for + and *, find bijection that satisfies all examples."""
    # State: dict char -> digit
    # Constraints per example: encode(op(lv, rv), len(out), rev_o) == out
    # Approach: enumerate assignments by example - use backtracking

    cfgs = {"+": op_cfg_plus, "*": op_cfg_mul}

    # Build per-example constraints in terms of symbol positions
    # Each example gives: e.g. (//+]]) -> reading two pairs as integers, op, result
    # Let me just enumerate possible bijections smartly.

    # Build pairings: for each example, given the two input pairs (as raw symbols),
    # output symbols form the encoded result.

    # Backtrack: assign digits to symbols one example at a time.

    results = []

    def try_example(idx, mp, used_digits):
        if idx == len(EXAMPLES):
            results.append(dict(mp))
            return
        inp, out = EXAMPLES[idx]
        op = inp[2]
        rL, rR, rO, sem = cfgs[op]
        in_syms = inp[0:2] + inp[3:5]
        all_syms = in_syms + out
        # Get unassigned symbols
        unassigned = [s for s in dict.fromkeys(all_syms) if s not in mp]
        avail = [d for d in range(10) if d not in used_digits]
        # Enumerate
        for perm in itertools.permutations(avail, len(unassigned)):
            new_mp = dict(mp)
            new_used = set(used_digits)
            ok = True
            for s, d in zip(unassigned, perm):
                new_mp[s] = d
                new_used.add(d)
            # Verify this example
            lv = decode_2c(inp[0:2], new_mp, rL)
            rv = decode_2c(inp[3:5], new_mp, rR)
            if lv is None or rv is None: continue
            raw = OP_FUNCS[sem](lv, rv)
            new_inv = {v: k for k, v in new_mp.items()}
            enc = encode(raw, len(out), new_inv, rO)
            if enc == out:
                try_example(idx + 1, new_mp, new_used)
                if results: return  # early exit

    try_example(0, {}, set())
    return results


# Try all combinations of (sem, transform) for + and *
plus_examples = [e for e in EXAMPLES if e[0][2] == "+"]
mul_examples = [e for e in EXAMPLES if e[0][2] == "*"]

print(f"Plus examples: {len(plus_examples)}, Mul examples: {len(mul_examples)}")

found = []
plus_ops = ["add", "sub", "rev_sub", "abs_diff", "add+1", "add-1"]
mul_ops = ["mul", "mul+1", "mul-1"]
# Be more flexible: try all 11 ops for both
all_ops = list(OP_FUNCS.keys())

count = 0
for sem_p in all_ops:
    for tr_p in TRANSFORMS:
        cfg_p = (tr_p[0], tr_p[1], tr_p[2], sem_p)
        for sem_m in all_ops:
            for tr_m in TRANSFORMS:
                cfg_m = (tr_m[0], tr_m[1], tr_m[2], sem_m)
                count += 1
                results = solve_constraint(cfg_p, cfg_m)
                if results:
                    for r in results:
                        found.append((cfg_p, cfg_m, r))
                    if len(found) > 5:
                        break
            if len(found) > 5: break
        if len(found) > 5: break
    if len(found) > 5: break

print(f"Tried {count} configs, found {len(found)} matches.")
for cfg_p, cfg_m, mp in found[:5]:
    print()
    print(f"  + config: {cfg_p}")
    print(f"  * config: {cfg_m}")
    print(f"  map: {mp}")
