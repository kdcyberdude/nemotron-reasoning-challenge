"""
V10 — V8 tiered solver + smart per-op priors (from V5b) + query-decoupled fits.

Lesson from V8 timing out on 35658269 (a 5-example problem with `|` = concat
and `:` = sub_signed): without priors, the CSP wastes time trying inapplicable
rules. V5b's `infer_priors` heuristic narrows the rule pool per op.

Combined:
1. V8's 5121-rule registry (tiered).
2. V5b-style priors: detect concat-only ops, sub_signed-only ops, etc., and
   restrict their rule pool aggressively in T1.
3. V7's query-decoupled fit counting (so we don't lose fits due to query symbols).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from solver_v7 import (
    RULES, RULE_NAMES, RULE_FUNCS, NUM_RULES,
    TimeBudgetExceeded,
)
from solver_v8 import TieredSolver, TIER1, TIER2, TIER3


# ---- compute priors ---------------------------------------------------
SUB_SIGNED_RULE_IDS = [i for i, n in enumerate(RULE_NAMES)
                      if n.startswith("sub_signed")]
CONCAT_RULE_IDS = [i for i, n in enumerate(RULE_NAMES)
                   if n.startswith("concat_pos")]
ARITH_RULE_IDS = [i for i, n in enumerate(RULE_NAMES)
                  if n in ("add", "abs_diff", "mul", "left", "right", "mod",
                           "floor_div", "min", "max", "gcd",
                           "bit_and", "bit_or", "bit_xor",
                           "add_p1", "add_m1", "mul_p1", "mul_m1")]


def is_concat_match(s0, s1, s3, s4, rsyms):
    """Is the example consistent with output being position-concat
    of the operand chars?"""
    if not all(c in (s0, s1, s3, s4) for c in rsyms):
        return False
    return True


def infer_priors(examples):
    """Return dict of op_sym -> list of rule_ids to prefer in T1."""
    by_sym = defaultdict(list)
    for ex in examples:
        by_sym[ex[2]].append(ex)
    priors = {}
    for op_sym, exs in by_sym.items():
        n = len(exs)
        starts = sum(1 for ex in exs if ex[5] and ex[5][0] == op_sym)
        concat_all = all(is_concat_match(ex[0], ex[1], ex[3], ex[4], ex[5])
                          for ex in exs)
        if n > 0 and starts == n:
            # All outputs start with op_sym -> sub_signed family
            priors[op_sym] = list(SUB_SIGNED_RULE_IDS)
        elif concat_all:
            # All outputs are subsets of operand chars -> concat family
            priors[op_sym] = list(CONCAT_RULE_IDS)
        elif starts > 0:
            # Some start with op-sym, others don't -> mixed
            priors[op_sym] = list(SUB_SIGNED_RULE_IDS) + list(ARITH_RULE_IDS)
        else:
            priors[op_sym] = None  # use default tier
    return priors


# ---- Solver with priors ----------------------------------------------
class PrioredSolver(TieredSolver):
    def __init__(self, examples, query, rule_pool, priors, **kwargs):
        super().__init__(examples, query, rule_pool, **kwargs)
        self.priors = priors or {}

    def _get_rules_for(self, op_sym):
        if op_sym in self.op_assign:
            return [self.op_assign[op_sym]]
        # If priors specify a small pool, use it
        if self.priors.get(op_sym):
            # Intersect with the current tier's pool
            pool_set = set(self.rule_pool)
            priored = [r for r in self.priors[op_sym] if r in pool_set]
            if priored:
                return priored
        return self.rule_pool

    def _process(self, idx):
        self._check_deadline()
        if self.fit_count >= self.max_fits:
            return
        if idx == len(self.examples):
            self.fit_count += 1
            if self.first_fit is None:
                self.first_fit = (dict(self.mapping), dict(self.op_assign))
            self._compute_query_restricted()
            return

        s0, s1, op_sym, s3, s4, rsyms = self.examples[idx]
        rlen = len(rsyms)
        rules_to_try = self._get_rules_for(op_sym)

        for d0 in self._vals(s0):
            n0 = self._assign(s0, d0)
            if n0 is None: continue
            for d1 in self._vals(s1):
                n1 = self._assign(s1, d1)
                if n1 is None: continue
                for d3 in self._vals(s3):
                    n3 = self._assign(s3, d3)
                    if n3 is None: continue
                    for d4 in self._vals(s4):
                        n4 = self._assign(s4, d4)
                        if n4 is None: continue
                        for rule_id in rules_to_try:
                            try:
                                r = RULE_FUNCS[rule_id](d0, d1, d3, d4, op_sym)
                            except Exception:
                                r = None
                            if r is None or len(r) == 0: continue
                            if isinstance(r[0], str):
                                prefix = r[0]; digits = r[1:]
                            else:
                                prefix = ""; digits = r
                            r_pos = 0
                            if prefix:
                                if not rsyms or rsyms[0] != prefix: continue
                                r_pos += 1
                            if len(digits) != rlen - r_pos: continue
                            bad = False
                            for d in digits:
                                if not isinstance(d, int) or d < 0 or d > 9:
                                    bad = True; break
                            if bad: continue
                            assigns = []
                            ok = True
                            for d in digits:
                                rs = rsyms[r_pos]
                                ns = self._assign(rs, d)
                                if ns is None: ok = False; break
                                assigns.append((rs, ns))
                                r_pos += 1
                            if ok:
                                op_new = op_sym not in self.op_assign
                                if op_new: self.op_assign[op_sym] = rule_id
                                self._process(idx + 1)
                                if op_new: del self.op_assign[op_sym]
                            for rs, ns in reversed(assigns):
                                self._undo(rs, ns)
                            if self.fit_count >= self.max_fits:
                                self._undo(s4, n4); self._undo(s3, n3)
                                self._undo(s1, n1); self._undo(s0, n0)
                                return
                        self._undo(s4, n4)
                    self._undo(s3, n3)
                self._undo(s1, n1)
            self._undo(s0, n0)


def solve_tiered_priored(data, budgets=(5, 12, 60)):
    examples = []
    for e in data["examples"]:
        inp = e["input_value"]; out = e["output_value"]
        examples.append((inp[0], inp[1], inp[2], inp[3], inp[4], tuple(out)))
    q = data["question"]
    query = (q[0], q[1], q[2], q[3], q[4])

    priors = infer_priors(examples)

    # Tier (name, rule_pool, budget, use_priors)
    # Priors apply ONLY in T1 (heuristic). T2/T3 use full pool to catch
    # cases where the heuristic was wrong.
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


def solve_one(problem, budgets=(5, 12, 60)):
    out = solve_tiered_priored(problem, budgets=budgets)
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
    print(f"V10: priored tiered ({len(TIER1)}/{len(TIER2)}/{len(TIER3)}), "
          f"budgets={budgets}, {len(problems)} problems, {n_workers} workers")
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
    verified = sum(1 for r in results if r.get("verified", False))
    print(f"\nDone in {time.time()-t0:.1f}s")
    print(f"Fits: {fits}/{len(results)} ({100*fits/len(results):.1f}%)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="all_cryptarithm.jsonl")
    ap.add_argument("--output", default="solver_v10_predictions.jsonl")
    ap.add_argument("--workers", type=int, default=46)
    ap.add_argument("--t1_budget", type=int, default=5)
    ap.add_argument("--t2_budget", type=int, default=12)
    ap.add_argument("--t3_budget", type=int, default=60)
    args = ap.parse_args()
    budgets = (args.t1_budget, args.t2_budget, args.t3_budget)
    run(args.input, args.output, args.workers, budgets)
