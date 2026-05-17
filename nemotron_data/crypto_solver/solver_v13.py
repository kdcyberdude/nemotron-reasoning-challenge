"""
V13 — Maximally expanded rule set + smart ordering + priors + parallel mining.

Adds ~10,000 rule variants beyond V11:
  - K1*L + K2*R + K3*L*R + K4*L^2 + K5*R^2 + C (full quadratic)
  - Operand transformation: L_sum_of_digits, L_product_of_digits
  - Different result encodings: mod-10/100/1000, integer-divide-by, etc.
  - Per-position formulas with 3 different cross-pair combinations
  - Output that puts L[0] or R[0] in specific positions
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

from solver_v7 import RULES as V7_RULES, RULE_NAMES, NUM_RULES
from solver_v10 import (
    PrioredSolver, infer_priors, SUB_SIGNED_RULE_IDS,
    CONCAT_RULE_IDS, ARITH_RULE_IDS,
)
from solver_v8 import TIER1, TIER2, TIER3
from solver_v11 import example_strength


def num_to_digits(n):
    if n is None or n < 0: return None
    if n == 0: return (0,)
    out = []
    while n > 0: out.append(n % 10); n //= 10
    return tuple(reversed(out))


# Build extra rules
def make_extra_rules():
    """Build extra rule library on top of V7's RULES."""
    extras = []  # list of (name, fn)
    readings = {
        'L': lambda d0,d1,d3,d4: 10*d0+d1,
        'Ls': lambda d0,d1,d3,d4: 10*d1+d0,
        'R': lambda d0,d1,d3,d4: 10*d3+d4,
        'Rs': lambda d0,d1,d3,d4: 10*d4+d3,
        'Lsum': lambda d0,d1,d3,d4: d0+d1,
        'Rsum': lambda d0,d1,d3,d4: d3+d4,
        'Lprod': lambda d0,d1,d3,d4: d0*d1,
        'Rprod': lambda d0,d1,d3,d4: d3*d4,
    }
    # Linear with extended K range — only "interesting" combinations
    # Limited to fewer readings to keep search manageable
    main_readings = [('L', readings['L']), ('R', readings['R']),
                     ('Ls', readings['Ls']), ('Rs', readings['Rs']),
                     ('Lsum', readings['Lsum']), ('Rsum', readings['Rsum'])]
    for an, af in main_readings:
        for bn, bf in main_readings:
            for K1 in (-2, -1, 0, 1, 2, 3):
                for K2 in (-2, -1, 0, 1, 2, 3):
                    if K1 == 0 and K2 == 0: continue
                    for C in (-2, -1, 0, 1, 2):
                        def f(d0,d1,d3,d4,op,af=af,bf=bf,K1=K1,K2=K2,C=C):
                            v = K1*af(d0,d1,d3,d4) + K2*bf(d0,d1,d3,d4) + C
                            if v < 0: return None
                            return num_to_digits(v)
                        extras.append((f"v13_{an}{bn}_K{K1}_{K2}_C{C}", f))
                        # Signed version
                        def fs(d0,d1,d3,d4,op,af=af,bf=bf,K1=K1,K2=K2,C=C):
                            v = K1*af(d0,d1,d3,d4) + K2*bf(d0,d1,d3,d4) + C
                            if v >= 0: return num_to_digits(v)
                            return (op,) + (num_to_digits(-v) or ())
                        extras.append((f"v13s_{an}{bn}_K{K1}_{K2}_C{C}", fs))
    # Quadratic (limited)
    for K3 in (1, -1):
        for an, af in [('L', readings['L']), ('Ls', readings['Ls'])]:
            for bn, bf in [('R', readings['R']), ('Rs', readings['Rs'])]:
                for K1 in (-1, 0, 1):
                    for K2 in (-1, 0, 1):
                        for C in (-1, 0, 1):
                            def f(d0,d1,d3,d4,op,af=af,bf=bf,K1=K1,K2=K2,K3=K3,C=C):
                                a = af(d0,d1,d3,d4); b = bf(d0,d1,d3,d4)
                                v = K1*a + K2*b + K3*a*b + C
                                if v < 0: return None
                                return num_to_digits(v)
                            extras.append((f"v13q_{an}{bn}_K{K1}_{K2}_{K3}_C{C}", f))
    return extras


EXTRAS = make_extra_rules()
print(f"[v13] Built {len(EXTRAS)} extra rules", flush=True)

# Combined rules: V7 base + V13 extras
COMBINED_NAMES = list(RULE_NAMES) + [n for n, _ in EXTRAS]
COMBINED_FNS = [fn for _, fn in V7_RULES] + [fn for _, fn in EXTRAS]
TIER_T1 = list(TIER1)
TIER_T2 = list(TIER2) + list(range(NUM_RULES, len(COMBINED_FNS)))
TIER_T3 = list(range(len(COMBINED_FNS)))


# Override RULE_FUNCS reference in solver_v10's PrioredSolver
# Simplest approach: copy PrioredSolver but use COMBINED_FNS instead
import solver_v7 as _v7
_orig_rule_funcs = _v7.RULE_FUNCS
_v7.RULE_FUNCS = COMBINED_FNS
_v7.RULE_NAMES = COMBINED_NAMES
_v7.NUM_RULES = len(COMBINED_FNS)


def solve_v13(data, budgets=(15, 30, 60)):
    raw_examples = []
    for e in data["examples"]:
        inp = e["input_value"]; out = e["output_value"]
        raw_examples.append((inp[0], inp[1], inp[2], inp[3], inp[4], tuple(out)))
    q = data["question"]
    query = (q[0], q[1], q[2], q[3], q[4])
    examples = sorted(raw_examples, key=example_strength)
    priors = infer_priors(examples)

    tiers = [
        ("T1p", TIER_T1, budgets[0], True),
        ("T1",  TIER_T1, budgets[0] // 2, False),
        ("T2",  TIER_T2, budgets[1], False),
        ("T3",  TIER_T3, budgets[2], False),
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
                op_map_named = {k: COMBINED_NAMES[v] for k, v in om.items()}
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
        "prediction": None, "fit_count": 0, "mapping": {}, "op_map": {},
        "strategy": "no-fit", "elapsed": time.time() - t0_overall,
        "timed_out": True,
    }


def solve_one(problem, budgets=(15, 30, 60)):
    out = solve_v13(problem, budgets=budgets)
    out["id"] = problem["id"]
    out["category"] = problem["category"]
    out["gold"] = problem.get("answer")
    out["model_correct"] = problem.get("model_correct")
    out["model_prediction"] = problem.get("model_prediction")
    out["verified"] = (out.get("prediction") is not None
                       and out.get("prediction") == out.get("gold"))
    return out


def run(input_path, output_path, n_workers, budgets):
    problems = [json.loads(l) for l in open(input_path)]
    print(f"V13: tiered with {len(COMBINED_FNS)} total rules, "
          f"budgets={budgets}, {len(problems)} problems, {n_workers} workers")
    results = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=n_workers) as exe:
        futs = {exe.submit(solve_one, p, budgets): p["id"] for p in problems}
        done = 0
        for fut in as_completed(futs):
            try: r = fut.result()
            except Exception as e: r = {"id": futs[fut], "error": str(e), "fit_count": 0}
            results.append(r); done += 1
            if done % 10 == 0 or done == len(problems):
                results.sort(key=lambda x: x["id"])
                with open(output_path, "w") as f:
                    for r in results: f.write(json.dumps(r) + "\n")
                fits = sum(1 for r in results if r.get("fit_count", 0) > 0)
                verified = sum(1 for r in results if r.get("verified", False))
                elapsed = time.time() - t0
                print(f"  [{done}/{len(problems)}] fits={fits} verified={verified} "
                      f"elapsed={elapsed:.0f}s", flush=True)
    print(f"\nDone in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="all_cryptarithm.jsonl")
    ap.add_argument("--output", default="solver_v13_predictions.jsonl")
    ap.add_argument("--workers", type=int, default=46)
    ap.add_argument("--t1_budget", type=int, default=10)
    ap.add_argument("--t2_budget", type=int, default=30)
    ap.add_argument("--t3_budget", type=int, default=120)
    args = ap.parse_args()
    budgets = (args.t1_budget, args.t2_budget, args.t3_budget)
    run(args.input, args.output, args.workers, budgets)
