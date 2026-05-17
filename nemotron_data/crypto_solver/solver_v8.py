"""
V8 — Tiered cooperative search.

Lesson from V7: 5121 rules + a single budget caused 150 timeouts where the
correct rule was simple (concat, add, etc.) but the solver burned its budget
exploring exotic rules first. Tiered approach:

Tier 1 (fast, ~50 rules, budget=5s):  core arithmetic + concat family + sub_signed
Tier 2 (medium, ~600 rules, budget=10s): linear K1*L + K2*R, swap variants, mods
Tier 3 (slow, ~5000 rules, budget=remaining): every parameterized rule

Each tier runs the FULL CSP with cooperative deadline; if any fit found, stop.
Also reuses V7's query-decoupled fit metric.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# Import V7's rule registry
from solver_v7 import (
    RULES, RULE_NAMES, RULE_FUNCS, NUM_RULES,
    Solver, TimeBudgetExceeded,
)


# --- Tier definitions: indices into RULES -------------------------------
def _index(name):
    try:
        return RULE_NAMES.index(name)
    except ValueError:
        return None


_T1_NAMES = [
    # Core arithmetic + canonical
    "add", "sub_signed", "abs_diff", "mul", "left", "right", "mod", "floor_div",
    "min", "max", "gcd", "bit_and", "bit_or", "bit_xor",
    # Concat permutations
    "concat_pos0123", "concat_pos2301", "concat_pos1023", "concat_pos2310",
    "concat_pos3210", "concat_pos0132",
    # 2-position concat patterns
    "concat_pos01", "concat_pos23", "concat_pos02", "concat_pos03",
    "concat_pos12", "concat_pos13", "concat_pos10", "concat_pos32",
    # Swap variants
    "add_sL", "add_sR", "add_sLR",
    "abs_sL", "abs_sR", "abs_sLR",
    "mul_sL", "mul_sR", "mul_sLR",
    "sub_signed_sL", "sub_signed_sR", "sub_signed_sLR",
    # Offsets
    "add_p1", "add_m1", "mul_p1", "mul_m1",
    # Mods
    "add_mod10", "add_mod100", "mul_mod10", "mul_mod100",
    # Single-digit
    "single_mod10_sum", "single_mod10_mul",
    # Digit-position
    "dpos2_sum_xy", "dpos2_diff_xy", "dpos2_xor_xy",
    "dpos2_sum_cross", "dpos2_diff_cross", "dpos2_xor_cross",
]
TIER1 = [_index(n) for n in _T1_NAMES if _index(n) is not None]


def _build_tier2():
    out = list(TIER1)
    seen = set(out)
    # Add all 'lin_' rules with K1, K2 in [-1, 0, 1, 2]
    for i, name in enumerate(RULE_NAMES):
        if name.startswith("lin_"):
            out.append(i); seen.add(i)
        elif name.startswith("dpos2_") or name.startswith("dpos3_const") or name.startswith("dpos3_") and name.endswith("_const0"):
            out.append(i); seen.add(i)
        elif name.startswith("concat_pos") and len(name) <= len("concat_pos") + 4:
            out.append(i); seen.add(i)
        elif name.startswith("comp_") and name.count("_") <= 4:
            out.append(i); seen.add(i)
    out = sorted(set(out))
    return out


TIER2 = _build_tier2()
TIER3 = list(range(NUM_RULES))


class TieredSolver(Solver):
    """Subclass that only iterates over a restricted rule pool."""

    def __init__(self, examples, query, rule_pool, **kwargs):
        super().__init__(examples, query, **kwargs)
        self.rule_pool = list(rule_pool)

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
        rules_to_try = (
            [self.op_assign[op_sym]] if op_sym in self.op_assign
            else self.rule_pool
        )

        for d0 in self._vals(s0):
            n0 = self._assign(s0, d0)
            if n0 is None:
                continue
            for d1 in self._vals(s1):
                n1 = self._assign(s1, d1)
                if n1 is None:
                    continue
                for d3 in self._vals(s3):
                    n3 = self._assign(s3, d3)
                    if n3 is None:
                        continue
                    for d4 in self._vals(s4):
                        n4 = self._assign(s4, d4)
                        if n4 is None:
                            continue
                        for rule_id in rules_to_try:
                            try:
                                r = RULE_FUNCS[rule_id](d0, d1, d3, d4, op_sym)
                            except Exception:
                                r = None
                            if r is None or len(r) == 0:
                                continue
                            if isinstance(r[0], str):
                                prefix = r[0]; digits = r[1:]
                            else:
                                prefix = ""; digits = r
                            r_pos = 0
                            if prefix:
                                if not rsyms or rsyms[0] != prefix:
                                    continue
                                r_pos += 1
                            if len(digits) != rlen - r_pos:
                                continue
                            bad = False
                            for d in digits:
                                if not isinstance(d, int) or d < 0 or d > 9:
                                    bad = True; break
                            if bad:
                                continue
                            assigns = []
                            ok = True
                            for d in digits:
                                rs = rsyms[r_pos]
                                ns = self._assign(rs, d)
                                if ns is None:
                                    ok = False; break
                                assigns.append((rs, ns))
                                r_pos += 1
                            if ok:
                                op_new = op_sym not in self.op_assign
                                if op_new:
                                    self.op_assign[op_sym] = rule_id
                                self._process(idx + 1)
                                if op_new:
                                    del self.op_assign[op_sym]
                            for rs, ns in reversed(assigns):
                                self._undo(rs, ns)
                            if self.fit_count >= self.max_fits:
                                self._undo(s4, n4)
                                self._undo(s3, n3)
                                self._undo(s1, n1)
                                self._undo(s0, n0)
                                return
                        self._undo(s4, n4)
                    self._undo(s3, n3)
                self._undo(s1, n1)
            self._undo(s0, n0)

    def _compute_query_restricted(self):
        qs0, qs1, qop, qs3, qs4 = self.query
        for s in (qs0, qs1, qs3, qs4):
            if s not in self.mapping:
                return
        d0 = self.mapping[qs0]; d1 = self.mapping[qs1]
        d3 = self.mapping[qs3]; d4 = self.mapping[qs4]
        rule_cand = (
            [self.op_assign[qop]] if qop in self.op_assign
            else self.rule_pool
        )
        d2s = {}
        for sym, d in self.mapping.items():
            d2s.setdefault(d, sym)
        for rule_id in rule_cand:
            try:
                r = RULE_FUNCS[rule_id](d0, d1, d3, d4, qop)
            except Exception:
                continue
            if r is None or len(r) == 0:
                continue
            if isinstance(r[0], str):
                parts = [r[0]]; digits = r[1:]
            else:
                parts = []; digits = r
            ok = True
            for d in digits:
                if not isinstance(d, int) or d not in d2s:
                    ok = False; break
                parts.append(d2s[d])
            if not ok:
                continue
            ans = "".join(parts)
            self.answers[ans] += 1
            if ans not in self.answer_info:
                op_info = {k: RULE_NAMES[v] for k, v in self.op_assign.items()}
                op_info[qop] = RULE_NAMES[rule_id]
                self.answer_info[ans] = (dict(self.mapping), op_info)


def solve_tiered(data, budgets=(5, 10, 30)):
    """Run tier 1, then tier 2, then tier 3. Stop early on first fit."""
    examples = []
    for e in data["examples"]:
        inp = e["input_value"]; out = e["output_value"]
        examples.append((inp[0], inp[1], inp[2], inp[3], inp[4], tuple(out)))
    q = data["question"]
    query = (q[0], q[1], q[2], q[3], q[4])

    tiers = [
        ("T1", TIER1, budgets[0]),
        ("T2", TIER2, budgets[1]),
        ("T3", TIER3, budgets[2]),
    ]

    t0_overall = time.time()
    best_result = None
    for tname, pool, budget in tiers:
        deadline = time.time() + budget
        solver = TieredSolver(examples, query, pool, unique=True,
                              max_fits=20, deadline=deadline)
        t0 = time.time()
        solver.solve()
        t_elapsed = time.time() - t0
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
                "tier_elapsed": t_elapsed,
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


def solve_one(problem, budgets=(5, 10, 30)):
    out = solve_tiered(problem, budgets=budgets)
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
    print(f"V8: tiered ({len(TIER1)}/{len(TIER2)}/{len(TIER3)} rules), "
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
    print(f"Verified: {verified}/{len(results)} ({100*verified/len(results):.1f}%)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="all_cryptarithm.jsonl")
    ap.add_argument("--output", default="solver_v8_predictions.jsonl")
    ap.add_argument("--workers", type=int, default=46)
    ap.add_argument("--t1_budget", type=int, default=5)
    ap.add_argument("--t2_budget", type=int, default=10)
    ap.add_argument("--t3_budget", type=int, default=30)
    args = ap.parse_args()
    budgets = (args.t1_budget, args.t2_budget, args.t3_budget)
    run(args.input, args.output, args.workers, budgets)
