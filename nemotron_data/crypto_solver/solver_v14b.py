"""
V14b — tighter pre-filter using output's positional constraints.

For each output position, we know which input position (if any) it MUST equal.
That's a strong constraint a rule must satisfy.

Use this to filter candidate rules quickly, then CSP across ops.
"""
from __future__ import annotations
import argparse, itertools, json, math, time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

# Reuse V14's rule library
from solver_v14 import RULES, csp_check


def positional_constraints(ex):
    """For each output position, return the input position index it must equal
    (0=d0, 1=d1, 2=d3, 3=d4, None=free), or 'OP' if it equals the op-symbol."""
    s0, s1, op, s3, s4, rsyms = ex
    input_chars = [s0, s1, s3, s4]
    out = []
    for c in rsyms:
        if c == op:
            out.append('OP')
        elif c in input_chars:
            out.append(input_chars.index(c))
        else:
            out.append(None)
    return out


def matches_constraints(rule_output, constraints, op_sym):
    """Does this rule output match the positional constraints?"""
    if rule_output is None: return False
    r_pos = 0
    if isinstance(rule_output[0], str):
        # Prefix
        if not constraints or constraints[0] != 'OP': return False
        if rule_output[0] != op_sym: return False
        r_pos = 1
    if len(rule_output) - r_pos != len(constraints) - r_pos:
        return False
    return True  # Length matches; constraints will be checked in CSP


def find_candidate_rules_v2(examples_by_op, deadline):
    """For each op, find rules consistent with POSITIONAL constraints."""
    candidates = {}
    for op_sym, exs in examples_by_op.items():
        if time.time() > deadline:
            candidates[op_sym] = []
            continue
        cands = []
        # Compute positional constraints per example
        constraints = []
        for s0, s1, s3, s4, rsyms in exs:
            constraints.append(positional_constraints((s0, s1, op_sym, s3, s4, rsyms)))

        for rname, rfn in RULES:
            ok = True
            for (s0, s1, s3, s4, rsyms), cons in zip(exs, constraints):
                # Need: for SOME (d0,d1,d3,d4), rule produces output matching positions.
                # Constraint: output[i] must = d_index if cons[i] is int.
                found = False
                # Try a few digit tuples
                for d0 in range(10):
                    for d1 in range(10):
                        if d1 == d0: continue
                        for d3 in range(10):
                            if d3 in (d0, d1): continue
                            for d4 in range(10):
                                if d4 in (d0, d1, d3): continue
                                try: r = rfn(d0, d1, d3, d4, op_sym)
                                except: continue
                                if r is None: continue
                                r_pos = 0
                                if isinstance(r[0], str):
                                    if not cons or cons[0] != 'OP': continue
                                    if r[0] != op_sym: continue
                                    r_pos = 1
                                if len(r) - r_pos != len(cons) - r_pos: continue
                                # Check positions
                                vals = [d0, d1, d3, d4]
                                match = True
                                for k in range(r_pos, len(r)):
                                    rd = r[k]
                                    cn = cons[k]
                                    if cn == 'OP': match = False; break
                                    if cn is None: continue  # Free
                                    if rd != vals[cn]: match = False; break
                                if match:
                                    found = True; break
                            if found: break
                        if found: break
                    if found: break
                if not found: ok = False; break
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

    candidates = find_candidate_rules_v2(by_op, t0 + budget * 0.4)
    op_list = list(by_op.keys())
    pool_sizes = [len(candidates[op]) for op in op_list]
    if any(s == 0 for s in pool_sizes):
        return {"id": problem["id"], "fit_count": 0, "strategy": "no-cand",
                "elapsed": time.time() - t0}
    print(f"  [{problem['id']}] candidate counts: {dict(zip(op_list, pool_sizes))}",
          flush=True)

    # Cap per-op pool (much higher now since filter is tighter)
    capped = [candidates[op][:500] for op in op_list]
    pools = capped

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
                "strategy": "v14b-fit",
                "elapsed": time.time() - t0,
            }
    return {
        "id": problem["id"],
        "fit_count": 0,
        "strategy": "v14b-no-fit",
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
    print(f"V14b: {len(RULES)} rules, {len(problems)} problems, "
          f"{args.workers} workers, budget {args.budget}s", flush=True)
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
