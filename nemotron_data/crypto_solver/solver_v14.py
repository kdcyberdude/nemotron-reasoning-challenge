"""
V14 — Deep brute force with conditional rules, op-as-constant, hours per problem.

Each rule is a Python function. The library is BIG:
1. V11's 5121 base rules.
2. Conditional rules: (predicate, rule_if_true, rule_if_false)
3. Op-symbol-as-constant rules: K1*L + K2*R + K3*ord(op_sym).
4. Output-template rules: (computed_val, L0, R0), (L0, computed_val, R0), etc.

For each stuck problem we spawn a worker that:
- Brute-forces over ALL digit permutations (max 9!)
- For each permutation, for each op-sym independently, finds candidate rules
- Joint check via CSP

User has agreed to spend HOURS to DAYS on this. Run with very large budgets.
"""
from __future__ import annotations
import argparse, itertools, json, math, time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed


def num_to_digits(n):
    if n is None or n < 0: return None
    if n == 0: return (0,)
    out = []
    while n > 0: out.append(n % 10); n //= 10
    return tuple(reversed(out))


# ---- BIG rule library ---------------------------------------------------
def build_rules():
    rules = []  # list of (name, fn) where fn(d0, d1, d3, d4, op_sym) -> tuple or None

    # ---- 1. Standard arithmetic with parameters ---------------------
    readings = {
        'L': lambda d0,d1,d3,d4: 10*d0+d1,
        'Ls': lambda d0,d1,d3,d4: 10*d1+d0,
        'R': lambda d0,d1,d3,d4: 10*d3+d4,
        'Rs': lambda d0,d1,d3,d4: 10*d4+d3,
        'Lsum': lambda d0,d1,d3,d4: d0+d1,
        'Rsum': lambda d0,d1,d3,d4: d3+d4,
        'Lprod': lambda d0,d1,d3,d4: d0*d1,
        'Rprod': lambda d0,d1,d3,d4: d3*d4,
        'L0': lambda d0,d1,d3,d4: d0,
        'L1': lambda d0,d1,d3,d4: d1,
        'R0': lambda d0,d1,d3,d4: d3,
        'R1': lambda d0,d1,d3,d4: d4,
    }
    main_readings = ['L', 'Ls', 'R', 'Rs', 'Lsum', 'Rsum']

    # K1*A + K2*B + C, ±signed
    for an in main_readings:
        for bn in main_readings:
            af = readings[an]; bf = readings[bn]
            for K1 in (-2, -1, 0, 1, 2, 3):
                for K2 in (-2, -1, 0, 1, 2, 3):
                    if K1 == 0 and K2 == 0: continue
                    for C in (-3, -2, -1, 0, 1, 2, 3, 5, 10):
                        def f(d0,d1,d3,d4,op,af=af,bf=bf,K1=K1,K2=K2,C=C):
                            v = K1*af(d0,d1,d3,d4) + K2*bf(d0,d1,d3,d4) + C
                            if v < 0: return None
                            return num_to_digits(v)
                        rules.append((f"lin_{an}{bn}_K{K1}_{K2}_C{C}", f))
                        def fs(d0,d1,d3,d4,op,af=af,bf=bf,K1=K1,K2=K2,C=C):
                            v = K1*af(d0,d1,d3,d4) + K2*bf(d0,d1,d3,d4) + C
                            if v >= 0: return num_to_digits(v)
                            return (op,) + (num_to_digits(-v) or ())
                        rules.append((f"lins_{an}{bn}_K{K1}_{K2}_C{C}", fs))

    # ---- 2. With L*R term (quadratic) ------------------------------
    for an in ['L', 'R']:
        for bn in ['L', 'R']:
            af = readings[an]; bf = readings[bn]
            for K3 in (-1, 1):
                for K1 in (-1, 0, 1):
                    for K2 in (-1, 0, 1):
                        for C in (-2, -1, 0, 1, 2):
                            def f(d0,d1,d3,d4,op,af=af,bf=bf,K1=K1,K2=K2,K3=K3,C=C):
                                a = af(d0,d1,d3,d4); b = bf(d0,d1,d3,d4)
                                v = K1*a + K2*b + K3*a*b + C
                                if v < 0: return None
                                return num_to_digits(v)
                            rules.append((f"quad_{an}{bn}_{K3}_{K1}_{K2}_C{C}", f))

    # ---- 3. Op-symbol as constant ----------------------------------
    # Use ord(op_sym) % SCALE as a constant.
    for SCALE in (10, 100):
        for K1 in (-1, 0, 1, 2):
            for K2 in (-1, 0, 1, 2):
                for K3 in (-1, 0, 1):  # coefficient for ord(op)%SCALE
                    if K1==0 and K2==0 and K3==0: continue
                    for C in (-5, -1, 0, 1, 5):
                        def f(d0,d1,d3,d4,op,K1=K1,K2=K2,K3=K3,SCALE=SCALE,C=C):
                            v = K1*(10*d0+d1) + K2*(10*d3+d4) + K3*(ord(op)%SCALE) + C
                            if v < 0: return None
                            return num_to_digits(v)
                        rules.append((f"op_K{K1}_{K2}_{K3}_S{SCALE}_C{C}", f))

    # ---- 4. Output template (computed_val, L0, R0) etc. ------------
    # X = computed_value 0..9 via various fns, template = position assignments
    # Each template produces a fixed-length tuple
    val_fns = [
        ('s_h', lambda L, R: (L+R) // 100),
        ('s_t', lambda L, R: ((L+R) // 10) % 10),
        ('s_u', lambda L, R: (L+R) % 10),
        ('d_t', lambda L, R: (abs(L-R) // 10) % 10),
        ('d_u', lambda L, R: abs(L-R) % 10),
        ('p_h', lambda L, R: (L*R) // 100),
        ('p_t', lambda L, R: ((L*R) // 10) % 10),
        ('p_u', lambda L, R: (L*R) % 10),
        ('xor_t', lambda L, R: (L^R) // 10),
        ('xor_u', lambda L, R: (L^R) % 10),
        ('and', lambda L, R: L & R),
        ('or_lo', lambda L, R: (L|R) % 10),
    ]
    # Template position assignments (output of length k)
    # For 3-char outputs:
    for vf_name, vf in val_fns:
        for tpl in [
            ('XL0R0', lambda d0,d1,d3,d4,X: (X, d0, d3)),
            ('L0XR0', lambda d0,d1,d3,d4,X: (d0, X, d3)),
            ('L0R0X', lambda d0,d1,d3,d4,X: (d0, d3, X)),
            ('XL0L0', lambda d0,d1,d3,d4,X: (X, d0, d0)),
            ('XR0R0', lambda d0,d1,d3,d4,X: (X, d3, d3)),
            ('L0L0X', lambda d0,d1,d3,d4,X: (d0, d0, X)),
            ('R0R0X', lambda d0,d1,d3,d4,X: (d3, d3, X)),
            ('XL1R1', lambda d0,d1,d3,d4,X: (X, d1, d4)),
            ('L1XR1', lambda d0,d1,d3,d4,X: (d1, X, d4)),
            ('XR0L0', lambda d0,d1,d3,d4,X: (X, d3, d0)),
        ]:
            def f(d0,d1,d3,d4,op,vf=vf,tpl=tpl):
                L=10*d0+d1; R=10*d3+d4
                try: X = vf(L, R)
                except: return None
                if X is None or X < 0 or X > 9: return None
                return tpl[1](d0,d1,d3,d4,X)
            rules.append((f"tpl3_{tpl[0]}_{vf_name}", f))

    # 2-char output templates  (rarer)
    for vf_name, vf in val_fns:
        for tpl in [
            ('XL0', lambda d0,d1,d3,d4,X: (X, d0)),
            ('XR0', lambda d0,d1,d3,d4,X: (X, d3)),
            ('XL1', lambda d0,d1,d3,d4,X: (X, d1)),
            ('XR1', lambda d0,d1,d3,d4,X: (X, d4)),
            ('L0X', lambda d0,d1,d3,d4,X: (d0, X)),
            ('R0X', lambda d0,d1,d3,d4,X: (d3, X)),
            ('XX', lambda d0,d1,d3,d4,X: (X, X)),
        ]:
            def f(d0,d1,d3,d4,op,vf=vf,tpl=tpl):
                L=10*d0+d1; R=10*d3+d4
                try: X = vf(L, R)
                except: return None
                if X is None or X < 0 or X > 9: return None
                return tpl[1](d0,d1,d3,d4,X)
            rules.append((f"tpl2_{tpl[0]}_{vf_name}", f))

    # ---- 5. Conditional rules ------------------------------------
    # if predicate: rule_if_true; else: rule_if_false
    # Simple predicates:
    predicates = [
        ('L_gt_R', lambda L, R: L > R),
        ('L_lt_R', lambda L, R: L < R),
        ('L_eq_R_low', lambda L, R: L // 10 == R // 10),
        ('LplusR_lt_100', lambda L, R: L + R < 100),
        ('LplusR_ge_100', lambda L, R: L + R >= 100),
        ('L0_eq_R0', lambda L, R: L // 10 == R // 10),
        ('L1_eq_R1', lambda L, R: L % 10 == R % 10),
        ('LxR_lt_100', lambda L, R: L * R < 100),
        ('LxR_ge_100', lambda L, R: L * R >= 100),
    ]
    base_arith = [
        ('add', lambda L, R, op: num_to_digits(L+R)),
        ('absd', lambda L, R, op: num_to_digits(abs(L-R))),
        ('mul', lambda L, R, op: num_to_digits(L*R)),
        ('sub_s', lambda L, R, op: num_to_digits(L-R) if L>=R else (op,)+(num_to_digits(R-L) or ())),
        ('mul_p1', lambda L, R, op: num_to_digits(L*R+1)),
        ('add_p1', lambda L, R, op: num_to_digits(L+R+1)),
    ]
    for pred_name, pred_fn in predicates:
        for t_name, t_fn in base_arith:
            for f_name, f_fn in base_arith:
                if t_name == f_name: continue
                def f(d0,d1,d3,d4,op,pred_fn=pred_fn,t_fn=t_fn,f_fn=f_fn):
                    L=10*d0+d1; R=10*d3+d4
                    try:
                        if pred_fn(L, R): return t_fn(L, R, op)
                        else: return f_fn(L, R, op)
                    except: return None
                rules.append((f"cond_{pred_name}_{t_name}_{f_name}", f))

    return rules


RULES = build_rules()
print(f"[v14] Built {len(RULES)} rules", flush=True)


# ---- CSP joint checker ----------------------------------------------
def csp_check(examples, op_rules, deadline):
    """Check if there's a digit map satisfying all examples under given rules."""
    mapping = {}; used = set(); found = [None]

    def assign(sym, d):
        if sym in mapping:
            return False if mapping[sym] != d else None
        if d in used: return None
        mapping[sym] = d; used.add(d); return True

    def undo(sym, was_new):
        if was_new is True:
            used.discard(mapping[sym]); del mapping[sym]

    def vals(sym):
        if sym in mapping: return (mapping[sym],)
        return tuple(d for d in range(10) if d not in used)

    def process(idx):
        if found[0] is not None: return
        if time.time() > deadline: return
        if idx == len(examples):
            found[0] = dict(mapping); return
        s0, s1, op, s3, s4, rsyms = examples[idx]
        rule_name, rfn = op_rules[op]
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
                        try: r = rfn(d0,d1,d3,d4,op)
                        except: r = None
                        if r is not None and len(r) > 0:
                            r_pos = 0
                            if isinstance(r[0], str):
                                if r[0] != rsyms[0]:
                                    undo(s4,n4); continue
                                r_pos = 1
                            if len(r) - r_pos == len(rsyms) - r_pos:
                                bad = False
                                for d in r[r_pos:]:
                                    if not isinstance(d, int) or d < 0 or d > 9:
                                        bad = True; break
                                if not bad:
                                    assigns = []
                                    ok = True
                                    for d in r[r_pos:]:
                                        rs = rsyms[r_pos]
                                        ns = assign(rs, d)
                                        if ns is None: ok = False; break
                                        assigns.append((rs, ns)); r_pos += 1
                                    if ok:
                                        process(idx + 1)
                                    for rs, ns in reversed(assigns):
                                        undo(rs, ns)
                        undo(s4, n4)
                        if found[0] is not None: break
                    undo(s3, n3)
                    if found[0] is not None: break
                undo(s1, n1)
                if found[0] is not None: break
            undo(s0, n0)
            if found[0] is not None: break

    process(0)
    return found[0]


def find_candidate_rules_per_op(examples_by_op, deadline):
    """For each op, find rules whose per-example length matches all examples
    (cheap filter)."""
    candidates = {}
    for op_sym, exs in examples_by_op.items():
        if time.time() > deadline:
            candidates[op_sym] = []
            continue
        cands = []
        for rname, rfn in RULES:
            ok = True
            for s0, s1, s3, s4, rsyms in exs:
                # Quick: does this rule produce SOME output of the right length?
                # Sample a few digit tuples
                found = False
                for d0 in (0, 3, 6, 9):
                    for d1 in (1, 4, 7):
                        for d3 in (0, 3, 6, 9):
                            for d4 in (1, 4, 7):
                                try: r = rfn(d0,d1,d3,d4,op_sym)
                                except: continue
                                if r is None: continue
                                r_len = len(r)
                                if isinstance(r[0], str):
                                    if r[0] == rsyms[0]:
                                        if len(r) == len(rsyms):
                                            found = True; break
                                else:
                                    if len(r) == len(rsyms):
                                        found = True; break
                            if found: break
                        if found: break
                    if found: break
                if not found:
                    ok = False; break
            if ok:
                cands.append((rname, rfn))
        candidates[op_sym] = cands
    return candidates


def solve_one(problem, budget=600):
    t0 = time.time()
    deadline = t0 + budget
    examples = []
    by_op = defaultdict(list)
    for e in problem["examples"]:
        inp = e["input_value"]; out = e["output_value"]
        ex = (inp[0], inp[1], inp[2], inp[3], inp[4], tuple(out))
        examples.append(ex)
        by_op[inp[2]].append((ex[0], ex[1], ex[3], ex[4], ex[5]))

    candidates = find_candidate_rules_per_op(by_op, t0 + budget * 0.3)
    op_list = list(by_op.keys())
    pool_sizes = [len(candidates[op]) for op in op_list]
    if any(s == 0 for s in pool_sizes):
        return {"id": problem["id"], "fit_count": 0, "strategy": "no-cand",
                "elapsed": time.time() - t0}
    print(f"  [{problem['id']}] candidate counts: {dict(zip(op_list, pool_sizes))}",
          flush=True)

    # Cap per-op pool
    capped = []
    for op in op_list:
        capped.append(candidates[op][:300])  # Limit per op
    pools = capped

    # CSP across combinations
    for combo in itertools.product(*pools):
        if time.time() > deadline: break
        op_rules = {op_list[i]: combo[i] for i in range(len(op_list))}
        m = csp_check(examples, op_rules, min(deadline, time.time() + 3.0))
        if m is not None:
            rule_names = {op: combo[i][0] for i, op in enumerate(op_list)}
            return {
                "id": problem["id"],
                "fit_count": 1,
                "mapping": m,
                "op_map": rule_names,
                "strategy": "v14-fit",
                "elapsed": time.time() - t0,
            }
    return {
        "id": problem["id"],
        "fit_count": 0,
        "strategy": "v14-no-fit",
        "elapsed": time.time() - t0,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--workers", type=int, default=46)
    ap.add_argument("--budget", type=int, default=600)
    args = ap.parse_args()

    problems = [json.loads(l) for l in open(args.input)]
    print(f"V14: {len(RULES)} rules, {len(problems)} problems, "
          f"{args.workers} workers, budget {args.budget}s/problem", flush=True)
    results = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as exe:
        futs = {exe.submit(solve_one, p, args.budget): p["id"] for p in problems}
        done = 0
        for fut in as_completed(futs):
            try: r = fut.result()
            except Exception as e: r = {"id": futs[fut], "error": str(e), "fit_count": 0}
            results.append(r); done += 1
            if done % 5 == 0 or done == len(problems):
                results.sort(key=lambda x: x["id"])
                with open(args.output, "w") as f:
                    for r in results: f.write(json.dumps(r) + "\n")
                fits = sum(1 for r in results if r.get("fit_count", 0) > 0)
                print(f"  [{done}/{len(problems)}] fits={fits} elapsed={time.time()-t0:.0f}s",
                      flush=True)
    print(f"\nDone in {time.time()-t0:.0f}s")
