"""
Rule miner — for each stuck problem, try many rule combinations and report what fits.

For each (op-symbol in problem), find the smallest set of rules that fit all its examples
under SOME consistent digit mapping (joint across ops).

Usage: python3 rule_miner.py --input stuck_138.jsonl --output miner_results.jsonl
"""
import json
import math
import time
import argparse
import itertools
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed


def num_to_digits(n):
    if n is None or n < 0: return None
    if n == 0: return (0,)
    out = []
    while n > 0: out.append(n % 10); n //= 10
    return tuple(reversed(out))


def build_rule_library():
    """Build a huge library of rule generators. Each rule is a function:
    f(d0, d1, d3, d4, op_sym) -> output (tuple or None).
    """
    rules = []

    # Numeric ops with various L/R readings and coefficients
    L_readers = [
        ('L', lambda d0,d1,d3,d4: 10*d0+d1),
        ('Ls', lambda d0,d1,d3,d4: 10*d1+d0),
        ('L0', lambda d0,d1,d3,d4: d0),
        ('L1', lambda d0,d1,d3,d4: d1),
    ]
    R_readers = [
        ('R', lambda d0,d1,d3,d4: 10*d3+d4),
        ('Rs', lambda d0,d1,d3,d4: 10*d4+d3),
        ('R0', lambda d0,d1,d3,d4: d3),
        ('R1', lambda d0,d1,d3,d4: d4),
    ]

    # K1*L + K2*R + C
    for ln, lr in L_readers:
        for rn, rr in R_readers:
            for K1 in (-2,-1,0,1,2,3):
                for K2 in (-2,-1,0,1,2,3):
                    if K1==0 and K2==0: continue
                    for C in (-2,-1,0,1,2,5,10,11):
                        def make_lin(lr=lr, rr=rr, K1=K1, K2=K2, C=C):
                            def rule(d0,d1,d3,d4,op):
                                v = K1*lr(d0,d1,d3,d4) + K2*rr(d0,d1,d3,d4) + C
                                if v < 0: return None
                                return num_to_digits(v)
                            return rule
                        def make_lin_signed(lr=lr, rr=rr, K1=K1, K2=K2, C=C):
                            def rule(d0,d1,d3,d4,op):
                                v = K1*lr(d0,d1,d3,d4) + K2*rr(d0,d1,d3,d4) + C
                                if v >= 0: return num_to_digits(v)
                                return (op,) + num_to_digits(-v)
                            return rule
                        rules.append((f"lin_{ln}_{rn}_K1{K1}_K2{K2}_C{C}", make_lin()))
                        rules.append((f"lins_{ln}_{rn}_K1{K1}_K2{K2}_C{C}", make_lin_signed()))

    # Multiplication variants
    for ln, lr in L_readers:
        for rn, rr in R_readers:
            for C in (-2,-1,0,1,2):
                def make_mul(lr=lr, rr=rr, C=C):
                    def rule(d0,d1,d3,d4,op):
                        v = lr(d0,d1,d3,d4) * rr(d0,d1,d3,d4) + C
                        if v < 0: return None
                        return num_to_digits(v)
                    return rule
                rules.append((f"mul_{ln}_{rn}_C{C}", make_mul()))

    # Bitwise/min/max
    for ln, lr in L_readers:
        for rn, rr in R_readers:
            for op_name, op_fn in [
                ('and', lambda a,b: a & b),
                ('or', lambda a,b: a | b),
                ('xor', lambda a,b: a ^ b),
                ('gcd', lambda a,b: math.gcd(a,b)),
                ('max', lambda a,b: max(a,b)),
                ('min', lambda a,b: min(a,b)),
                ('abs', lambda a,b: abs(a-b)),
            ]:
                def make_bit(lr=lr, rr=rr, op_fn=op_fn):
                    def rule(d0,d1,d3,d4,op):
                        try: v = op_fn(lr(d0,d1,d3,d4), rr(d0,d1,d3,d4))
                        except: return None
                        if v is None or v < 0: return None
                        return num_to_digits(v)
                    return rule
                rules.append((f"{op_name}_{ln}_{rn}", make_bit()))

    # Concat patterns (position-based output)
    for k in (1, 2, 3, 4, 5):
        for positions in itertools.product([0, 1, 2, 3], repeat=k):
            def make_concat(positions=positions):
                def rule(d0,d1,d3,d4,op):
                    vals = [d0, d1, d3, d4]
                    return tuple(vals[p] for p in positions)
                return rule
            rules.append((f"concat_{''.join(map(str,positions))}", make_concat()))

    # Concat with op-symbol embedded
    for k in (2, 3, 4):
        for positions in itertools.product([0,1,2,3,'OP'], repeat=k):
            if 'OP' not in positions: continue
            def make_concat_op(positions=positions):
                def rule(d0,d1,d3,d4,op):
                    vals = [d0, d1, d3, d4]
                    out = []
                    for p in positions:
                        if p == 'OP': out.append(op)
                        else: out.append(vals[p])
                    return tuple(out)
                return rule
            rules.append((f"concatop_{''.join(str(p) for p in positions)}", make_concat_op()))

    # Per-position digit formulas
    fns = [
        ('sum10', lambda x, y: (x + y) % 10),
        ('diff', lambda x, y: abs(x - y)),
        ('xor', lambda x, y: x ^ y),
        ('and', lambda x, y: x & y),
        ('or', lambda x, y: x | y),
        ('mul10', lambda x, y: (x * y) % 10),
        ('max', lambda x, y: max(x, y)),
        ('min', lambda x, y: min(x, y)),
    ]
    for fn_name, fn in fns:
        # k=2: pairs
        for pairs in [((0,2),(1,3)), ((0,3),(1,2)), ((1,2),(0,3)),
                      ((0,1),(2,3)), ((2,3),(0,1)), ((0,2),(0,3))]:
            def make_dpos2(pairs=pairs, fn=fn):
                def rule(d0,d1,d3,d4,op):
                    vals=[d0,d1,d3,d4]
                    try:
                        out = tuple(fn(vals[p[0]], vals[p[1]]) for p in pairs)
                    except: return None
                    if any(v < 0 or v > 9 for v in out): return None
                    return out
                return rule
            rules.append((f"dpos2_{fn_name}_{pairs}", make_dpos2()))

    # Standard arithmetic with mod
    for mod in (10, 100, 1000):
        for op_name, op_fn in [
            ('add', lambda a,b: a+b),
            ('mul', lambda a,b: a*b),
            ('abs', lambda a,b: abs(a-b)),
        ]:
            def make_mod(op_fn=op_fn, mod=mod):
                def rule(d0,d1,d3,d4,op):
                    L = 10*d0+d1; R = 10*d3+d4
                    v = op_fn(L, R) % mod
                    return num_to_digits(v)
                return rule
            rules.append((f"{op_name}_mod{mod}", make_mod()))

    return rules


RULE_LIB = build_rule_library()
print(f"[miner] {len(RULE_LIB)} rules built", flush=True)


def mine_problem(problem, budget=60):
    """For the given problem, find a (digit_map, op_rule_map) satisfying all examples.
    Try every (digit permutation) × (rule combination per op).
    """
    t0 = time.time()
    examples = []
    chars = set()
    for ex in problem['examples']:
        i = ex['input_value']; o = ex['output_value']
        chars.update(i); chars.update(o)
        examples.append((i[0], i[1], i[2], i[3], i[4], tuple(o)))
    chars = sorted(chars)
    syms = sorted(set(c for c in chars if not (
        c == examples[0][2] and any(c == ex[2] for ex in examples)
    )))
    # Just include all chars as digit symbols; op-syms can also be digit-symbols here
    if len(chars) > 10:
        # Can't bijectively assign
        return None
    syms = chars  # all chars get a digit

    # Group by op
    by_op = defaultdict(list)
    for ex in examples:
        by_op[ex[2]].append(ex)

    # For each op, precompute candidate rules + their per-example (d_tuple, output_digits)
    # For each rule, for each example, find ALL (d0,d1,d3,d4) tuples that produce the right output.
    # Then for joint consistency, we need digits to align across ops.

    # Step 1: For each (op, rule), compute: per-example -> set of (d0,d1,d3,d4)->(output digits)
    op_rules = {}  # op -> list of (rule_name, rule_fn)
    for op in by_op:
        rules = []
        for rname, rfn in RULE_LIB:
            ok = True
            for s0, s1, _, s3, s4, rsyms in by_op[op]:
                # Check if rule can produce SOMETHING of right length
                found = False
                for d0 in range(0, 10):
                    for d1 in range(0, 10):
                        for d3 in range(0, 10):
                            for d4 in range(0, 10):
                                try: r = rfn(d0, d1, d3, d4, op)
                                except: continue
                                if r is None: continue
                                if len(r) != len(rsyms): continue
                                # Check that prefix (if any) matches
                                if isinstance(r[0], str):
                                    if r[0] != rsyms[0]: continue
                                found = True; break
                            if found: break
                        if found: break
                    if found: break
                if not found: ok = False; break
            if ok: rules.append((rname, rfn))
        op_rules[op] = rules
        if time.time() - t0 > budget * 0.3: break

    if not op_rules: return None

    # Step 2: Try CSP with each combination of rules
    # For now, just take the FIRST rule for each op and try
    op_syms = list(by_op.keys())
    pool_sizes = [len(op_rules.get(op, [])) for op in op_syms]
    if any(s == 0 for s in pool_sizes):
        return None

    # Brute force: try combinations
    from itertools import product
    for combo in product(*[op_rules[op] for op in op_syms]):
        if time.time() - t0 > budget: break
        rule_per_op = dict(zip(op_syms, combo))
        # Test if there's a consistent digit mapping
        # CSP: for each example, given the rule, find digit assignments.
        m = csp_check(examples, rule_per_op, time.time() + min(2.0, budget - (time.time() - t0)))
        if m is not None:
            return {"mapping": m, "op_map": {op: r[0] for op, r in rule_per_op.items()}}
    return None


def csp_check(examples, rule_per_op, deadline):
    """Find a digit mapping satisfying all examples under given rules."""
    mapping = {}
    used = set()
    fit = [None]

    def assign(sym, d):
        if sym in mapping:
            return False if mapping[sym] != d else None
        if d in used: return None
        mapping[sym] = d; used.add(d)
        return True

    def undo(sym, was_new):
        if was_new is False:
            used.discard(mapping[sym])
            del mapping[sym]

    def vals(sym):
        if sym in mapping: return (mapping[sym],)
        return tuple(d for d in range(10) if d not in used)

    def process(idx):
        if time.time() > deadline: return
        if fit[0] is not None: return
        if idx == len(examples):
            fit[0] = dict(mapping)
            return
        s0, s1, op, s3, s4, rsyms = examples[idx]
        rule_name, rule_fn = rule_per_op[op]
        for d0 in vals(s0):
            n0 = assign(s0, d0)
            if n0 is None: continue
            for d1 in vals(s1):
                n1 = assign(s1, d1)
                if n1 is None: continue
                for d3 in vals(s3):
                    n3 = assign(s3, d3)
                    if n3 is None: continue
                    for d4 in vals(s4):
                        n4 = assign(s4, d4)
                        if n4 is None: continue
                        try: r = rule_fn(d0, d1, d3, d4, op)
                        except: r = None
                        if r is None: undo(s4, n4); continue
                        # Match against rsyms
                        r_pos = 0
                        if isinstance(r[0], str):
                            if r[0] != rsyms[0]:
                                undo(s4, n4); continue
                            r_pos = 1
                            digits = r[1:]
                        else:
                            digits = r
                        if len(digits) != len(rsyms) - r_pos:
                            undo(s4, n4); continue
                        bad = False
                        for d in digits:
                            if not isinstance(d, int) or d < 0 or d > 9:
                                bad = True; break
                        if bad:
                            undo(s4, n4); continue
                        assigns = []
                        ok = True
                        for d in digits:
                            rs = rsyms[r_pos]
                            ns = assign(rs, d)
                            if ns is None: ok = False; break
                            assigns.append((rs, ns))
                            r_pos += 1
                        if ok: process(idx + 1)
                        for rs, ns in reversed(assigns):
                            undo(rs, ns)
                        undo(s4, n4)
                        if fit[0] is not None: break
                    undo(s3, n3)
                    if fit[0] is not None: break
                undo(s1, n1)
                if fit[0] is not None: break
            undo(s0, n0)
            if fit[0] is not None: break

    process(0)
    return fit[0]


def solve_one(problem, budget=60):
    t0 = time.time()
    res = mine_problem(problem, budget=budget)
    return {
        "id": problem["id"],
        "fit_count": 1 if res else 0,
        "mapping": res.get("mapping", {}) if res else {},
        "op_map": res.get("op_map", {}) if res else {},
        "strategy": "miner-fit" if res else "miner-no-fit",
        "elapsed": time.time() - t0,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--workers", type=int, default=46)
    ap.add_argument("--budget", type=int, default=120)
    args = ap.parse_args()

    problems = []
    with open(args.input) as f:
        for line in f:
            problems.append(json.loads(line))
    print(f"Miner: {len(problems)} problems, {args.workers} workers, budget {args.budget}s")
    results = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as exe:
        futs = {exe.submit(solve_one, p, args.budget): p["id"] for p in problems}
        done = 0
        for fut in as_completed(futs):
            try:
                r = fut.result()
            except Exception as e:
                r = {"id": futs[fut], "error": str(e), "fit_count": 0}
            results.append(r)
            done += 1
            if done % 10 == 0 or done == len(problems):
                results.sort(key=lambda x: x["id"])
                with open(args.output, "w") as f:
                    for r in results:
                        f.write(json.dumps(r) + "\n")
                fits = sum(1 for r in results if r.get("fit_count", 0) > 0)
                print(f"  [{done}/{len(problems)}] fits={fits} elapsed={time.time()-t0:.0f}s",
                      flush=True)
    print(f"\nDone in {time.time()-t0:.0f}s")
