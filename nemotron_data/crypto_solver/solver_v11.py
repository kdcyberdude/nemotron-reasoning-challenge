"""
V11 — V10 + smarter example ordering + bigger budgets.

Key insight from 9eacc9a2: the problem has `+` = L+R+1 (add_p1) and `-` = sub_signed.
Both rules ARE in V10's pool, but V10 times out because:
  1. The first example processed (`:^ - :[ = -{`) has many compatible digit assignments
     (any `:, ^, [` with `^ < [` and `[-^` ≤ 9 works → ~720 partial fits).
  2. CSP then has to try each one against subsequent examples with 56 rules.

Fix: re-order examples by *constraint strength* (most-constraining first).
A constraint is strong if:
  - Output is short (1-digit output is very constraining)
  - Many output symbols are already known
  - Operands have few unknown symbols

Also: bigger budgets per tier, and *no priors restriction* in fallback tiers so we
don't miss less common rules.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

from solver_v7 import (
    RULES, RULE_NAMES, RULE_FUNCS, NUM_RULES,
)
from solver_v8 import TIER1, TIER2, TIER3
from solver_v10 import (
    PrioredSolver, infer_priors,
    SUB_SIGNED_RULE_IDS, CONCAT_RULE_IDS, ARITH_RULE_IDS,
)


# ---- Example reordering -----------------------------------------------
def example_strength(ex):
    """Lower = more constraining (process first)."""
    s0, s1, op, s3, s4, rsyms = ex
    # Output length is biggest factor — shorter output = tighter constraint
    out_len = len(rsyms)
    # Distinct symbols in input
    distinct_in = len(set([s0, s1, s3, s4]))
    # Distinct symbols total (operands + output)
    distinct_total = len(set([s0, s1, s3, s4] + list(rsyms)))
    # Strong constraint: short output, fewer distinct symbols
    return (out_len, distinct_total, distinct_in)


def solve_v11(data, budgets=(15, 30, 60)):
    """Run V11 with smart ordering and tiered budgets."""
    raw_examples = []
    for e in data["examples"]:
        inp = e["input_value"]; out = e["output_value"]
        raw_examples.append((inp[0], inp[1], inp[2], inp[3], inp[4], tuple(out)))
    q = data["question"]
    query = (q[0], q[1], q[2], q[3], q[4])

    # Re-order examples: most constraining first
    examples = sorted(raw_examples, key=example_strength)

    priors = infer_priors(examples)

    tiers = [
        ("T1p", TIER1, budgets[0], True),
        ("T1",  TIER1, budgets[0] // 2, False),
        ("T2",  TIER2, budgets[1], False),
        ("T3",  TIER3, budgets[2], False),
    ]

    t0_overall = time.time()
    for tname, pool, budget, use_priors in tiers:
        deadline = time.time() + budget
        p = priors if use_priors else {}
        solver = PrioredSolver(examples, query, pool, p,
                               unique=True, max_fits=20, deadline=deadline)
        solver.solve()
        if solver.fit_count > 0:
            if solver.answers:
                best, _ = solver.answers.most_common(1)[0]
                m, om = solver.answer_info[best]
                op_map_named = dict(om)
                strategy = f"fit-query-pred-{tname}"
                prediction = best
            else:
                m, om = solver.first_fit
                op_map_named = {k: RULE_NAMES[v] for k, v in om.items()}
                strategy = f"fit-example-only-{tname}"
                prediction = None
            return {
                "prediction": prediction,
                "fit_count": solver.fit_count,
                "mapping": dict(m),
                "op_map": op_map_named,
                "strategy": strategy,
                "elapsed": time.time() - t0_overall,
                "timed_out": False,
            }
    return {
        "prediction": None,
        "fit_count": 0,
        "mapping": {},
        "op_map": {},
        "strategy": "no-fit",
        "elapsed": time.time() - t0_overall,
        "timed_out": True,
    }


def solve_one(problem, budgets=(15, 30, 60)):
    out = solve_v11(problem, budgets=budgets)
    out["id"] = problem["id"]
    out["category"] = problem["category"]
    out["gold"] = problem.get("answer")
    out["model_correct"] = problem.get("model_correct")
    out["model_prediction"] = problem.get("model_prediction")
    out["verified"] = (out.get("prediction") is not None
                       and out.get("prediction") == out.get("gold"))
    return out


def run(input_path, output_path, n_workers, budgets):
    problems = []
    with open(input_path) as f:
        for line in f:
            problems.append(json.loads(line))
    print(f"V11: smart ordering, {len(problems)} problems, {n_workers} workers, budgets={budgets}")
    results = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=n_workers) as exe:
        futures = {exe.submit(solve_one, p, budgets): p["id"] for p in problems}
        done = 0
        for fut in as_completed(futures):
            pid = futures[fut]
            try:
                r = fut.result()
            except Exception as e:
                r = {"id": pid, "error": str(e), "prediction": None,
                     "fit_count": 0, "strategy": "error"}
            results.append(r)
            done += 1
            if done % 25 == 0 or done == len(problems):
                results.sort(key=lambda x: x["id"])
                with open(output_path, "w") as f:
                    for r in results:
                        f.write(json.dumps(r) + "\n")
                fits = sum(1 for r in results if r.get("fit_count", 0) > 0)
                verified = sum(1 for r in results if r.get("verified", False))
                elapsed = time.time() - t0
                print(f"  [{done}/{len(problems)}] fits={fits} verified={verified} "
                      f"elapsed={elapsed:.0f}s", flush=True)
    results.sort(key=lambda x: x["id"])
    with open(output_path, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    fits = sum(1 for r in results if r.get("fit_count", 0) > 0)
    print(f"\nDone in {time.time()-t0:.1f}s")
    print(f"Fits: {fits}/{len(results)} ({100*fits/len(results):.1f}%)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="all_cryptarithm.jsonl")
    ap.add_argument("--output", default="solver_v11_predictions.jsonl")
    ap.add_argument("--workers", type=int, default=46)
    ap.add_argument("--t1_budget", type=int, default=15)
    ap.add_argument("--t2_budget", type=int, default=30)
    ap.add_argument("--t3_budget", type=int, default=60)
    args = ap.parse_args()
    budgets = (args.t1_budget, args.t2_budget, args.t3_budget)
    run(args.input, args.output, args.workers, budgets)
