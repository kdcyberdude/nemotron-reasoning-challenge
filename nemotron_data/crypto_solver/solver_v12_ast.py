"""
V12 — AST-based program synthesis with iterative deepening.

For each op-symbol in the problem, search for a program (expression tree) that fits
all that op's examples under some digit mapping. Programs are enumerated by size:

    program ::= atom | unop(program) | binop(program, program)

    atom    ::= d0 | d1 | d3 | d4 | L | R | L_swap | R_swap | const(0..9) | op_as_int
    binop   ::= +, -, *, //, %, |d|, &, |, ^, max, min, gcd
    unop    ::= -x, abs, +1, -1, %10, %100, *10, //10

The output of evaluating the program is interpreted as `num_to_digits` and
matched against the example output. If the program produces a tuple (like a
position-concat rule), we match directly.

After finding candidate programs per op (those that fit ALL examples for that op
under some digit-mapping), we CSP-search across ops for joint consistency.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed


def num_to_digits(n):
    if n is None or n < 0: return None
    if n == 0: return (0,)
    out = []
    while n > 0:
        out.append(n % 10); n //= 10
    return tuple(reversed(out))


# ---- AST building blocks ---------------------------------------------
BINOPS = {
    '+':   lambda a, b: a + b,
    '-':   lambda a, b: a - b,
    '*':   lambda a, b: a * b,
    '//':  lambda a, b: None if b == 0 else a // b,
    '%':   lambda a, b: None if b == 0 else a % b,
    '|d|': lambda a, b: abs(a - b),
    'max': lambda a, b: max(a, b),
    'min': lambda a, b: min(a, b),
    '&':   lambda a, b: a & b,
    '|':   lambda a, b: a | b,
    '^':   lambda a, b: a ^ b,
    'gcd': lambda a, b: math.gcd(a, b),
}
UNOPS = {
    'neg':  lambda x: -x,
    'abs':  lambda x: abs(x),
    '+1':   lambda x: x + 1,
    '-1':   lambda x: x - 1,
    '%10':  lambda x: x % 10,
    '%100': lambda x: x % 100,
    '*10':  lambda x: x * 10,
    '//10': lambda x: x // 10,
    'sq':   lambda x: x * x,
}


def make_atom_evals():
    """Return dict atom_id -> function (d0,d1,d3,d4) -> int."""
    out = {}
    out['d0'] = lambda d0,d1,d3,d4: d0
    out['d1'] = lambda d0,d1,d3,d4: d1
    out['d3'] = lambda d0,d1,d3,d4: d3
    out['d4'] = lambda d0,d1,d3,d4: d4
    out['L']  = lambda d0,d1,d3,d4: 10*d0 + d1
    out['R']  = lambda d0,d1,d3,d4: 10*d3 + d4
    out['Ls'] = lambda d0,d1,d3,d4: 10*d1 + d0
    out['Rs'] = lambda d0,d1,d3,d4: 10*d4 + d3
    out['Lsum'] = lambda d0,d1,d3,d4: d0 + d1
    out['Rsum'] = lambda d0,d1,d3,d4: d3 + d4
    out['LR_sum'] = lambda d0,d1,d3,d4: d0 + d1 + d3 + d4
    for k in (0, 1, 2, 3, 4, 5, 10, 11):
        out[f'c{k}'] = lambda d0,d1,d3,d4, k=k: k
    return out


ATOM_FNS = make_atom_evals()
ATOM_NAMES = list(ATOM_FNS.keys())


def gen_programs_size_le(max_size):
    """Yield (name, fn) pairs."""
    # Size 0: atoms
    for name in ATOM_NAMES:
        yield (name, ATOM_FNS[name])

    if max_size < 1: return

    # Size 1: unop(atom), binop(atom, atom)
    size1_progs = []
    for opn in UNOPS:
        for a in ATOM_NAMES:
            af = ATOM_FNS[a]; uf = UNOPS[opn]
            def f(d0,d1,d3,d4, af=af, uf=uf):
                try: return uf(af(d0,d1,d3,d4))
                except: return None
            size1_progs.append((f"{opn}({a})", f))
    for opn in BINOPS:
        bf = BINOPS[opn]
        for a in ATOM_NAMES:
            for b in ATOM_NAMES:
                af = ATOM_FNS[a]; bff = ATOM_FNS[b]
                def f(d0,d1,d3,d4, af=af, bff=bff, bf=bf):
                    try: return bf(af(d0,d1,d3,d4), bff(d0,d1,d3,d4))
                    except: return None
                size1_progs.append((f"({a}{opn}{b})", f))
    for p in size1_progs: yield p

    if max_size < 2: return

    # Size 2: combine size-1 with atom
    common_ops = ['+', '-', '*', '|d|', '//', '%']
    for opn in common_ops:
        bf = BINOPS[opn]
        for name1, f1 in size1_progs:
            for a in ATOM_NAMES:
                af = ATOM_FNS[a]
                def f(d0,d1,d3,d4, f1=f1, af=af, bf=bf):
                    try:
                        v1 = f1(d0,d1,d3,d4); v2 = af(d0,d1,d3,d4)
                        if v1 is None: return None
                        return bf(v1, v2)
                    except: return None
                yield (f"({name1}{opn}{a})", f)
                def f2(d0,d1,d3,d4, f1=f1, af=af, bf=bf):
                    try:
                        v1 = f1(d0,d1,d3,d4); v2 = af(d0,d1,d3,d4)
                        if v1 is None: return None
                        return bf(v2, v1)
                    except: return None
                yield (f"({a}{opn}{name1})", f2)


def find_programs_for_op(examples_for_op, op_sym, programs, deadline):
    """Return programs (and per-example valid digit-tuples) that fit ALL examples
    of this op under SOME digit-mapping per example."""
    out = []
    for prog_name, prog_fn in programs:
        if time.time() > deadline: break
        # Check each example: for SOME (d0,d1,d3,d4), program output (as digit-tuple) equals rsyms-as-target
        # Note: rsyms might use the op_sym as prefix (sub_signed-like)
        ok_all = True
        for s0, s1, s3, s4, rsyms in examples_for_op:
            target_len = len(rsyms)
            found = False
            # try signed prefix?
            allow_prefix = (rsyms and rsyms[0] == op_sym)
            for d0 in range(10):
                for d1 in range(10):
                    for d3 in range(10):
                        for d4 in range(10):
                            try: v = prog_fn(d0, d1, d3, d4)
                            except: continue
                            if v is None: continue
                            # Try both positive and signed-prefix interpretation
                            if isinstance(v, tuple):
                                if len(v) == target_len:
                                    found = True; break
                            else:
                                if v >= 0:
                                    dg = num_to_digits(v)
                                    if dg and len(dg) == target_len:
                                        found = True; break
                                if v < 0 and allow_prefix:
                                    dg = num_to_digits(-v)
                                    if dg and len(dg) + 1 == target_len:
                                        found = True; break
                        if found: break
                    if found: break
                if found: break
            if not found:
                ok_all = False; break
        if ok_all:
            out.append((prog_name, prog_fn))
    return out


# ---- CSP joint check ---------------------------------------------------
def csp_joint(examples, program_per_op, deadline, op_sym_set):
    """Check if there's a digit mapping satisfying all examples under given programs."""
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
        prog_fn = program_per_op[op]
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
                        try: v = prog_fn(d0, d1, d3, d4)
                        except: v = None
                        if v is not None:
                            # Convert to digits
                            digits = None
                            r_pos = 0
                            allow_prefix = (rsyms and rsyms[0] == op and op not in '0123456789')
                            if isinstance(v, tuple):
                                digits = v
                            elif isinstance(v, int):
                                if v >= 0:
                                    digits = num_to_digits(v)
                                elif allow_prefix:
                                    sd = num_to_digits(-v)
                                    if sd is not None:
                                        digits = (op,) + sd
                            if digits is not None and len(digits) == len(rsyms):
                                # Check first char if it's a prefix
                                if isinstance(digits[0], str):
                                    if digits[0] != rsyms[0]:
                                        digits = None
                                    else:
                                        r_pos = 1
                                if digits is not None:
                                    assigns = []
                                    ok = True
                                    for d in digits[r_pos:]:
                                        if not isinstance(d, int) or d < 0 or d > 9:
                                            ok = False; break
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


def solve_with_ast(problem, budget=120, max_size=1):
    t0 = time.time()
    deadline = t0 + budget
    examples = []
    by_op = defaultdict(list)
    op_syms = set()
    for e in problem["examples"]:
        inp = e["input_value"]; out = e["output_value"]
        ex = (inp[0], inp[1], inp[2], inp[3], inp[4], tuple(out))
        examples.append(ex)
        by_op[ex[2]].append((ex[0], ex[1], ex[3], ex[4], ex[5]))
        op_syms.add(ex[2])

    # Find candidate programs per op (per-example length check)
    op_candidates = {}
    programs = list(gen_programs_size_le(max_size))
    per_op_budget = (budget * 0.4) / len(op_syms)
    for op_sym, op_exs in by_op.items():
        cands = find_programs_for_op(op_exs, op_sym, programs,
                                      time.time() + per_op_budget)
        op_candidates[op_sym] = cands

    if not all(op_candidates.values()):
        return None

    # CSP across combinations
    op_list = list(op_candidates.keys())
    pools = [op_candidates[op] for op in op_list]
    pool_sizes = [len(p) for p in pools]
    print(f"  [{problem['id']}] Candidate counts: {dict(zip(op_list, pool_sizes))}", flush=True)

    # Cap pool size
    capped_pools = [p[:200] for p in pools]

    for combo in itertools.product(*capped_pools):
        if time.time() > deadline: break
        prog_per_op = {op: combo[i][1] for i, op in enumerate(op_list)}
        m = csp_joint(examples, prog_per_op, min(deadline, time.time() + 2.0),
                      op_syms)
        if m is not None:
            rule_names = {op: combo[i][0] for i, op in enumerate(op_list)}
            return {"mapping": m, "op_map": rule_names}
    return None


def solve_one(problem, budget=120):
    t0 = time.time()
    try:
        res = solve_with_ast(problem, budget=budget, max_size=2)
    except Exception as e:
        return {"id": problem["id"], "error": str(e), "fit_count": 0,
                "strategy": "ast-error", "elapsed": time.time() - t0}
    elapsed = time.time() - t0
    if res is None:
        return {"id": problem["id"], "fit_count": 0,
                "strategy": "ast-no-fit", "elapsed": elapsed}
    return {
        "id": problem["id"],
        "fit_count": 1,
        "mapping": res["mapping"],
        "op_map": res["op_map"],
        "strategy": "ast-fit",
        "elapsed": elapsed,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--workers", type=int, default=46)
    ap.add_argument("--budget", type=int, default=180)
    args = ap.parse_args()

    problems = [json.loads(l) for l in open(args.input)]
    print(f"V12 AST: {len(problems)} problems, {args.workers} workers, budget {args.budget}s")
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
