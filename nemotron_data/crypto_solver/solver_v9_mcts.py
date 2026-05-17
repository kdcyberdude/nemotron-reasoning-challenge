"""
V9 — Program synthesis via AST search (iterative deepening + MCTS for deep).

For each problem, search the space of expression-tree programs:

    program ::= atom | unop(program) | binop(program, program)
    atom    ::= d0 | d1 | d3 | d4 | L | R | L_swap | R_swap | const(0..9) | op_sym
    unop    ::= -x | abs(x) | x+1 | x-1 | x%10 | x%100 | x*10 | x//10
    binop   ::= +, -, *, //, %, abs_diff, max, min, &, |, ^, gcd

Output of a program ranges over integers; if integer-valued, we encode it via
`num_to_digits`. Programs producing tuples (concat-like) are handled separately.

Strategy:
1. Iterative deepening by AST size, depth 0..3 (exhaustive).
2. For each candidate program p:
     run CSP over digit-assignments × op-symbol → program-id selection.
3. Programs are generated lazily; we cache evaluation results per (digit-tuple, program).

This module exposes solve_one(problem, budget) for use as a fallback after V8.
"""
from __future__ import annotations

import json
import math
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed


# ---- helpers -----------------------------------------------------------
def num_to_digits(n):
    if n is None or n < 0:
        return None
    if n == 0:
        return (0,)
    out = []
    while n > 0:
        out.append(n % 10); n //= 10
    return tuple(reversed(out))


# ---- AST evaluator -----------------------------------------------------
# Each program is a tuple: ('atom', kind) | ('unop', op, child) | ('binop', op, a, b)
# Evaluator returns an int OR None (on error like div by 0).
BINOPS = {
    '+':  lambda a, b: a + b,
    '-':  lambda a, b: a - b,
    '*':  lambda a, b: a * b,
    '//': lambda a, b: None if b == 0 else a // b,
    '%':  lambda a, b: None if b == 0 else a % b,
    '|d|':lambda a, b: abs(a - b),
    'max':lambda a, b: max(a, b),
    'min':lambda a, b: min(a, b),
    '&':  lambda a, b: a & b,
    '|':  lambda a, b: a | b,
    '^':  lambda a, b: a ^ b,
    'gcd':lambda a, b: math.gcd(a, b),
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
}


def eval_ast(p, d0, d1, d3, d4):
    tag = p[0]
    if tag == 'atom':
        kind = p[1]
        if kind == 'd0': return d0
        if kind == 'd1': return d1
        if kind == 'd3': return d3
        if kind == 'd4': return d4
        if kind == 'L':  return d0*10 + d1
        if kind == 'R':  return d3*10 + d4
        if kind == 'Ls': return d1*10 + d0
        if kind == 'Rs': return d4*10 + d3
        if kind == 'LR': return d0 + d1 + d3 + d4
        if isinstance(kind, int): return kind
        return None
    if tag == 'unop':
        v = eval_ast(p[2], d0, d1, d3, d4)
        if v is None: return None
        try: return UNOPS[p[1]](v)
        except Exception: return None
    if tag == 'binop':
        a = eval_ast(p[2], d0, d1, d3, d4)
        if a is None: return None
        b = eval_ast(p[3], d0, d1, d3, d4)
        if b is None: return None
        try: return BINOPS[p[1]](a, b)
        except Exception: return None
    return None


# ---- program generators ------------------------------------------------
ATOMS = (
    ('atom', 'd0'),
    ('atom', 'd1'),
    ('atom', 'd3'),
    ('atom', 'd4'),
    ('atom', 'L'),
    ('atom', 'R'),
    ('atom', 'Ls'),
    ('atom', 'Rs'),
    ('atom', 0),
    ('atom', 1),
    ('atom', 2),
    ('atom', 5),
    ('atom', 10),
)


def gen_programs_up_to_size(max_size):
    """Yields programs by size (count of operators)."""
    yield from ATOMS  # size 0
    if max_size < 1:
        return
    # Size 1: unop(atom), binop(atom, atom)
    size1 = []
    for op in UNOPS:
        for a in ATOMS:
            size1.append(('unop', op, a))
    for op in BINOPS:
        for a in ATOMS:
            for b in ATOMS:
                size1.append(('binop', op, a, b))
    yield from size1
    if max_size < 2:
        return
    # Size 2: unop(size1), binop(size1, atom), binop(atom, size1)
    size2 = []
    for op in UNOPS:
        for s in size1:
            size2.append(('unop', op, s))
    common_binops = ['+', '-', '*', '|d|', 'max', 'min', '//', '%']
    for op in common_binops:
        for s in size1:
            for a in ATOMS:
                size2.append(('binop', op, s, a))
                size2.append(('binop', op, a, s))
    yield from size2


def pretty(p):
    tag = p[0]
    if tag == 'atom':
        return str(p[1])
    if tag == 'unop':
        return f"{p[1]}({pretty(p[2])})"
    if tag == 'binop':
        return f"({pretty(p[2])}{p[1]}{pretty(p[3])})"
    return "?"


# ---- per-op rule discovery via per-example match ----------------------
# Strategy: for each op-symbol, find programs that, with SOME digit-mapping,
# satisfy ALL examples for that op. Then check joint consistency across ops.

def find_per_op_programs(op_examples, programs, max_keep=5, deadline=None):
    """Given examples for one op-symbol, find programs that with some
    digit-mapping match every example.

    op_examples: list of (s0, s1, s3, s4, output_syms)
    programs: iterable of program ASTs
    Returns a list of (program, list-of-feasible-digit-assignments)
    """
    matches = []
    for prog in programs:
        if deadline is not None and time.time() > deadline:
            break
        # For this program, find digit assignments that satisfy all examples.
        # Strategy: for each example separately, find candidate digit-tuples,
        # then intersect across examples for shared symbols.
        valid_for_each = []
        for s0, s1, s3, s4, rsyms in op_examples:
            cands = []
            # If rsyms is integer-output: convert
            # We try every (d0,d1,d3,d4) in [0..9]^4 (uniqueness check later)
            for d0 in range(10):
                for d1 in range(10):
                    for d3 in range(10):
                        for d4 in range(10):
                            v = eval_ast(prog, d0, d1, d3, d4)
                            if v is None: continue
                            digits = num_to_digits(v)
                            if digits is None: continue
                            if len(digits) != len(rsyms): continue
                            cands.append(((d0, d1, d3, d4), digits))
            valid_for_each.append(cands)
        if any(not v for v in valid_for_each):
            continue
        matches.append((prog, valid_for_each))
        if len(matches) >= max_keep:
            break
    return matches


# ---- CSP combining all ops --------------------------------------------
def csp_solve(examples, programs_per_op, deadline):
    """Given a candidate program per op, find a global digit mapping
    satisfying all examples.

    examples: list of (s0,s1,op_sym,s3,s4,rsyms)
    programs_per_op: dict op_sym -> program AST
    Returns mapping dict if feasible, else None.
    """
    mapping = {}
    used = set()
    fit_found = [False]

    def assign(sym, d):
        if sym in mapping:
            return None if mapping[sym] != d else False
        if d in used:
            return None
        mapping[sym] = d; used.add(d)
        return True

    def undo(sym, was_new):
        if was_new is True:
            used.discard(mapping[sym])
            del mapping[sym]

    def vals(sym):
        if sym in mapping:
            return (mapping[sym],)
        return tuple(d for d in range(10) if d not in used)

    def process(idx):
        if time.time() > deadline:
            return
        if fit_found[0]:
            return
        if idx == len(examples):
            fit_found[0] = True
            return
        s0, s1, op_sym, s3, s4, rsyms = examples[idx]
        prog = programs_per_op[op_sym]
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
                        v = eval_ast(prog, d0, d1, d3, d4)
                        if v is None:
                            undo(s4, n4); continue
                        digits = num_to_digits(v)
                        if digits is None or len(digits) != len(rsyms):
                            undo(s4, n4); continue
                        assigns = []
                        ok = True
                        for d, rs in zip(digits, rsyms):
                            ns = assign(rs, d)
                            if ns is None:
                                ok = False; break
                            assigns.append((rs, ns))
                        if ok:
                            process(idx + 1)
                        for rs, ns in reversed(assigns):
                            undo(rs, ns)
                        undo(s4, n4)
                        if fit_found[0]: break
                    undo(s3, n3)
                    if fit_found[0]: break
                undo(s1, n1)
                if fit_found[0]: break
            undo(s0, n0)
            if fit_found[0]: break

    process(0)
    return mapping if fit_found[0] else None


def solve_via_ast(problem, budget=60, max_size=2):
    """Brute-force AST search per op-symbol, then CSP combine."""
    examples = []
    by_op = {}
    for e in problem["examples"]:
        inp = e["input_value"]; out = e["output_value"]
        rec = (inp[0], inp[1], inp[2], inp[3], inp[4], tuple(out))
        examples.append(rec)
        by_op.setdefault(inp[2], []).append((inp[0], inp[1], inp[3], inp[4], tuple(out)))

    deadline = time.time() + budget
    programs = list(gen_programs_up_to_size(max_size))

    # For each op_sym, find candidate programs (those where SOME digit-assignment fits each example).
    op_candidates = {}
    for op_sym, op_exs in by_op.items():
        if time.time() > deadline:
            break
        # For each program, check if it fits ALL examples for this op (with some digit assignment per example).
        # Cheap pre-filter via per-example match.
        cands = []
        for prog in programs:
            if time.time() > deadline: break
            ok_all = True
            for s0, s1, s3, s4, rsyms in op_exs:
                # Quick check: does this program produce output of correct LENGTH for SOME digit assignment?
                # We need to know: for some (d0,d1,d3,d4), |num_to_digits(eval(prog))| == len(rsyms)
                found = False
                # Sample a few digit assignments
                for d0 in range(0, 10, 2):
                    for d1 in range(0, 10, 3):
                        for d3 in range(0, 10, 2):
                            for d4 in range(0, 10, 3):
                                v = eval_ast(prog, d0, d1, d3, d4)
                                if v is None: continue
                                dg = num_to_digits(v)
                                if dg is not None and len(dg) == len(rsyms):
                                    found = True; break
                            if found: break
                        if found: break
                    if found: break
                if not found:
                    ok_all = False; break
            if ok_all:
                cands.append(prog)
        op_candidates[op_sym] = cands

    # Now combine across ops via CSP
    op_syms = list(op_candidates.keys())
    if not op_syms:
        return None

    best = None
    # Iterate product of candidate programs across op-symbols
    from itertools import product
    pools = [op_candidates[s] for s in op_syms]
    pool_sizes = [len(p) for p in pools]
    # Limit to avoid blow-up
    total_combs = 1
    for ps in pool_sizes:
        total_combs *= ps
    if total_combs > 10**6:
        # Truncate each pool
        pools = [p[:min(50, len(p))] for p in pools]

    for combo in product(*pools):
        if time.time() > deadline: break
        progs_per_op = dict(zip(op_syms, combo))
        m = csp_solve(examples, progs_per_op, deadline)
        if m is not None:
            best = (m, progs_per_op)
            break

    if best is None:
        return None
    m, progs_per_op = best
    return {
        "mapping": dict(m),
        "op_map": {s: pretty(p) for s, p in progs_per_op.items()},
    }


def solve_one(problem, budget=60):
    t0 = time.time()
    res = solve_via_ast(problem, budget=budget, max_size=2)
    elapsed = time.time() - t0
    if res is None:
        return {
            "id": problem["id"],
            "prediction": None,
            "fit_count": 0,
            "strategy": "ast-no-fit",
            "elapsed": elapsed,
        }
    return {
        "id": problem["id"],
        "prediction": None,  # could compute, but for now just fit
        "fit_count": 1,
        "mapping": res["mapping"],
        "op_map": res["op_map"],
        "strategy": "ast-fit",
        "elapsed": elapsed,
    }


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--workers", type=int, default=46)
    ap.add_argument("--budget", type=int, default=60)
    args = ap.parse_args()

    problems = []
    with open(args.input) as f:
        for line in f:
            problems.append(json.loads(line))
    print(f"V9-AST: {len(problems)} problems, budget {args.budget}s")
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
