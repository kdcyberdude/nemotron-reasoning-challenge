"""
V5b — same rule families as V5 but with cooperative time-checks inside the CSP
loop and no position-permutation rules (those exploded the search space).

Cooperative time check: each call to `_process` recomputes whether the wall-clock
deadline has passed; if so the search aborts cleanly. Multiprocessing workers
honor the deadline without relying on signal delivery.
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


# -------- helpers ----------------------------------------------------------
def num_to_digits(n):
    if n is None or n < 0:
        return None
    if n == 0:
        return (0,)
    out = []
    while n > 0:
        out.append(n % 10)
        n //= 10
    return tuple(reversed(out))


def is_concat_example(ex):
    s0, s1, _op, s3, s4, rsyms = ex
    return rsyms == (s0, s1, s3, s4) or rsyms == (s3, s4, s0, s1)


# -------- rule registry ----------------------------------------------------
def make_arith(op_fn, swap_l=False, swap_r=False, offset=0, mod=None):
    def rule(d0, d1, d3, d4, op):
        a = (d1 * 10 + d0) if swap_l else (d0 * 10 + d1)
        b = (d4 * 10 + d3) if swap_r else (d3 * 10 + d4)
        try:
            v = op_fn(a, b)
        except Exception:
            return None
        if v is None:
            return None
        v += offset
        if mod is not None:
            v = v % mod
        return num_to_digits(v)
    return rule


def make_sub_signed(swap_l=False, swap_r=False):
    def rule(d0, d1, d3, d4, op):
        a = (d1 * 10 + d0) if swap_l else (d0 * 10 + d1)
        b = (d4 * 10 + d3) if swap_r else (d3 * 10 + d4)
        if a >= b:
            return num_to_digits(a - b)
        nd = num_to_digits(b - a)
        if nd is None:
            return None
        return (op,) + nd
    return rule


def safe_div(a, b): return None if b == 0 else a // b
def safe_mod(a, b): return None if b == 0 else a % b


def rule_concat(d0, d1, d3, d4, op): return (d0, d1, d3, d4)
def rule_rev_concat(d0, d1, d3, d4, op): return (d3, d4, d0, d1)
def rule_dsum10(d0, d1, d3, d4, op): return ((d0 + d3) % 10, (d1 + d4) % 10)
def rule_dabs(d0, d1, d3, d4, op): return (abs(d0 - d3), abs(d1 - d4))
def rule_dmax(d0, d1, d3, d4, op): return (max(d0, d3), max(d1, d4))
def rule_dmin(d0, d1, d3, d4, op): return (min(d0, d3), min(d1, d4))
def rule_dxor(d0, d1, d3, d4, op): return (d0 ^ d3, d1 ^ d4)


RULES = [
    # Tier-1: core arithmetic
    ("add",         make_arith(lambda a, b: a + b)),
    ("abs",         make_arith(lambda a, b: abs(a - b))),
    ("mul",         make_arith(lambda a, b: a * b)),
    ("concat",      rule_concat),
    ("rev_concat",  rule_rev_concat),
    ("sub_signed",  make_sub_signed()),
    ("left",        make_arith(lambda a, b: a)),
    ("right",       make_arith(lambda a, b: b)),
    ("mod",         make_arith(safe_mod)),
    ("floor_div",   make_arith(safe_div)),
    ("min",         make_arith(lambda a, b: min(a, b))),
    ("max",         make_arith(lambda a, b: max(a, b))),
    # Tier-2: bit / gcd / lcm
    ("gcd",         make_arith(math.gcd)),
    ("lcm",         make_arith(lambda a, b: 0 if a == 0 or b == 0 else (a * b) // math.gcd(a, b))),
    ("bit_and",     make_arith(lambda a, b: a & b)),
    ("bit_or",      make_arith(lambda a, b: a | b)),
    ("bit_xor",     make_arith(lambda a, b: a ^ b)),
    # Tier-3: swap variants
    ("add_sL",      make_arith(lambda a, b: a + b, swap_l=True)),
    ("add_sR",      make_arith(lambda a, b: a + b, swap_r=True)),
    ("add_sB",      make_arith(lambda a, b: a + b, swap_l=True, swap_r=True)),
    ("abs_sL",      make_arith(lambda a, b: abs(a - b), swap_l=True)),
    ("abs_sR",      make_arith(lambda a, b: abs(a - b), swap_r=True)),
    ("abs_sB",      make_arith(lambda a, b: abs(a - b), swap_l=True, swap_r=True)),
    ("mul_sL",      make_arith(lambda a, b: a * b, swap_l=True)),
    ("mul_sR",      make_arith(lambda a, b: a * b, swap_r=True)),
    ("mul_sB",      make_arith(lambda a, b: a * b, swap_l=True, swap_r=True)),
    ("sub_signed_sL", make_sub_signed(swap_l=True)),
    ("sub_signed_sR", make_sub_signed(swap_r=True)),
    ("sub_signed_sB", make_sub_signed(swap_l=True, swap_r=True)),
    # Tier-4: offsets
    ("sum_minus_1", make_arith(lambda a, b: a + b, offset=-1)),
    ("sum_plus_1",  make_arith(lambda a, b: a + b, offset=+1)),
    ("mul_minus_1", make_arith(lambda a, b: a * b, offset=-1)),
    ("mul_plus_1",  make_arith(lambda a, b: a * b, offset=+1)),
    # Tier-5: modular
    ("add_mod_100", make_arith(lambda a, b: a + b, mod=100)),
    ("mul_mod_100", make_arith(lambda a, b: a * b, mod=100)),
    ("add_mod_10",  make_arith(lambda a, b: a + b, mod=10)),
    ("mul_mod_10",  make_arith(lambda a, b: a * b, mod=10)),
    # Tier-6: digit-wise
    ("dsum10",      rule_dsum10),
    ("dabs",        rule_dabs),
    ("dmax",        rule_dmax),
    ("dmin",        rule_dmin),
    ("dxor",        rule_dxor),
]
RULE_NAMES = [r[0] for r in RULES]
RULE_FUNCS = [r[1] for r in RULES]
NUM_RULES = len(RULES)

TIER1 = list(range(0, 12))
TIER2 = list(range(0, 18))
TIER3 = list(range(0, 30))
TIER4 = list(range(0, 34))
TIER5 = list(range(0, 38))
TIER6 = list(range(NUM_RULES))


def infer_priors(examples):
    by_sym = defaultdict(list)
    for ex in examples:
        by_sym[ex[2]].append(ex)

    priors = {}
    for sym, exs in by_sym.items():
        n = len(exs)
        starts = sum(1 for ex in exs if ex[5] and ex[5][0] == sym)
        if n > 0 and starts == n:
            priors[sym] = [
                RULE_NAMES.index("sub_signed"),
                RULE_NAMES.index("sub_signed_sL"),
                RULE_NAMES.index("sub_signed_sR"),
                RULE_NAMES.index("sub_signed_sB"),
            ]
        elif starts > 0:
            priors[sym] = TIER4  # sub_signed family + standard
        else:
            priors[sym] = [i for i in TIER6 if not RULE_NAMES[i].startswith("sub_signed")]
    return priors


# -------- CSP solver with cooperative deadline ----------------------------
class TimeBudgetExceeded(Exception):
    pass


class Solver:
    def __init__(self, examples, query, unique=True, max_solutions=500,
                 priors=None, deadline=None):
        self.examples = examples
        self.query = query
        self.unique = unique
        self.mapping = {}
        self.used = set()
        self.op_assign = {}
        self.answers = Counter()
        self.answer_info = {}
        self.max_solutions = max_solutions
        self.priors = priors or {}
        self.deadline = deadline  # absolute time.time() value
        self._check_counter = 0

    def _check_deadline(self):
        self._check_counter += 1
        if self._check_counter & 0x3FF:  # every 1024 calls
            return
        if self.deadline is not None and time.time() > self.deadline:
            raise TimeBudgetExceeded()

    def solve(self):
        try:
            self._process(0)
        except TimeBudgetExceeded:
            pass
        if not self.answers:
            return None, ({}, {}), 0
        best, best_count = self.answers.most_common(1)[0]
        total = sum(self.answers.values())
        if not self.unique and total > 1 and best_count < total * 0.35:
            return None, ({}, {}), total
        return best, self.answer_info.get(best, ({}, {})), total

    def _process(self, idx):
        self._check_deadline()
        if len(self.answers) >= self.max_solutions:
            return
        if idx == len(self.examples):
            self._compute_query()
            return

        s0, s1, op_sym, s3, s4, rsyms = self.examples[idx]
        rlen = len(rsyms)
        rules_to_try = (
            [self.op_assign[op_sym]] if op_sym in self.op_assign
            else self.priors.get(op_sym, TIER6)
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
                            if r is None:
                                continue
                            if isinstance(r[0], str):
                                prefix = r[0]
                                digits = r[1:]
                            else:
                                prefix = ""
                                digits = r
                            r_pos = 0
                            if prefix:
                                if not rsyms or rsyms[r_pos] != prefix:
                                    continue
                                r_pos += 1
                            if len(digits) != rlen - r_pos:
                                continue
                            assigns = []
                            ok = True
                            for d in digits:
                                rs = rsyms[r_pos]
                                ns = self._assign(rs, d)
                                if ns is None:
                                    ok = False
                                    break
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

                            if len(self.answers) >= self.max_solutions:
                                self._undo(s4, n4)
                                self._undo(s3, n3)
                                self._undo(s1, n1)
                                self._undo(s0, n0)
                                return

                        self._undo(s4, n4)
                    self._undo(s3, n3)
                self._undo(s1, n1)
            self._undo(s0, n0)

    def _vals(self, sym):
        if sym in self.mapping:
            return (self.mapping[sym],)
        if self.unique:
            return tuple(d for d in range(10) if d not in self.used)
        return range(10)

    def _assign(self, sym, dig):
        if sym in self.mapping:
            return False if self.mapping[sym] == dig else None
        if self.unique and dig in self.used:
            return None
        self.mapping[sym] = dig
        if self.unique:
            self.used.add(dig)
        return True

    def _undo(self, sym, was_new):
        if was_new is True:
            if self.unique:
                self.used.discard(self.mapping[sym])
            del self.mapping[sym]

    def _compute_query(self):
        qs0, qs1, qop, qs3, qs4 = self.query
        for s in (qs0, qs1, qs3, qs4):
            if s not in self.mapping:
                return

        d0 = self.mapping[qs0]; d1 = self.mapping[qs1]
        d3 = self.mapping[qs3]; d4 = self.mapping[qs4]
        rule_cand = (
            [self.op_assign[qop]] if qop in self.op_assign
            else self.priors.get(qop, TIER6)
        )

        d2s = {}
        for s, d in self.mapping.items():
            d2s.setdefault(d, s)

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
                if d not in d2s:
                    ok = False
                    break
                parts.append(d2s[d])
            if not ok:
                continue
            ans = "".join(parts)
            self.answers[ans] += 1
            if ans not in self.answer_info:
                op_info = {k: RULE_NAMES[v] for k, v in self.op_assign.items()}
                op_info[qop] = RULE_NAMES[rule_id]
                self.answer_info[ans] = (dict(self.mapping), op_info)


def solve_problem(data, total_budget_s=30):
    examples = []
    for e in data["examples"]:
        inp = e["input_value"]
        out = e["output_value"]
        examples.append((inp[0], inp[1], inp[2], inp[3], inp[4], tuple(out)))
    q = data["question"]
    query = (q[0], q[1], q[2], q[3], q[4])

    concat_ops, nonconcat_ops = set(), set()
    for ex in examples:
        (concat_ops if is_concat_example(ex) else nonconcat_ops).add(ex[2])
    q_op = query[2]
    if q_op in concat_ops and q_op not in nonconcat_ops:
        for ex in examples:
            if ex[2] == q_op and is_concat_example(ex):
                s0, s1, _, s3, s4, rsyms = ex
                if rsyms == (s0, s1, s3, s4):
                    return {"prediction": query[0]+query[1]+query[3]+query[4],
                            "op_map": {q_op: "concat"}, "mapping": {},
                            "n_consistent": 1, "strategy": "concat-shortcut"}
                return {"prediction": query[3]+query[4]+query[0]+query[1],
                        "op_map": {q_op: "rev_concat"}, "mapping": {},
                        "n_consistent": 1, "strategy": "rev_concat-shortcut"}

    arith = [ex for ex in examples if not is_concat_example(ex)]
    priors = infer_priors(arith)

    tier_seq = [
        ("t1", TIER1), ("t2", TIER2), ("t3", TIER3),
        ("t4", TIER4), ("t5", TIER5), ("t6", TIER6),
    ]
    # Budget split: most time to the early tiers
    budgets = [3, 3, 5, 5, 7, total_budget_s - 23]
    if budgets[-1] < 3: budgets[-1] = 3
    start = time.time()

    for unique in (True, False):
        for (tname, tier), tb in zip(tier_seq, budgets):
            deadline = time.time() + tb
            tpriors = {sym: [i for i in p if i in tier] for sym, p in priors.items()}
            tpriors = {sym: (v if v else priors.get(sym, TIER6)) for sym, v in tpriors.items()}
            s = Solver(arith, query, unique=unique, priors=tpriors, deadline=deadline)
            ans, (mapping, op_map), n = s.solve()
            if ans is not None:
                return {"prediction": ans, "mapping": mapping, "op_map": op_map,
                        "n_consistent": n,
                        "strategy": f"csp-{'unique' if unique else 'nonunique'}-{tname}"}
            if time.time() - start > total_budget_s:
                break

    return {"prediction": None, "mapping": {}, "op_map": {},
            "n_consistent": 0, "strategy": "no-solution"}


def solve_one(problem, total_budget_s=30):
    t0 = time.time()
    try:
        result = solve_problem(problem, total_budget_s=total_budget_s)
    except Exception as exc:
        result = {"prediction": None, "mapping": {}, "op_map": {},
                  "n_consistent": 0, "strategy": f"error: {exc}"}
    result["elapsed"] = time.time() - t0
    result["timed_out"] = (time.time() - t0) > total_budget_s
    result["id"] = problem["id"]
    result["category"] = problem["category"]
    result["gold"] = problem.get("answer")
    result["model_correct"] = problem.get("model_correct")
    result["model_prediction"] = problem.get("model_prediction")
    result["verified"] = (result["prediction"] is not None and result["prediction"] == result["gold"])
    return result


def run(input_path, output_path, n_workers, budget_s):
    problems = [json.loads(line) for line in open(input_path)]
    print(f"Loaded {len(problems)} problems, workers={n_workers}, budget={budget_s}s/problem", flush=True)
    t0 = time.time()
    results = []

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futures = [pool.submit(solve_one, p, budget_s) for p in problems]
        done = 0
        for fut in as_completed(futures):
            res = fut.result()
            results.append(res)
            done += 1
            if done % 50 == 0 or done == len(problems):
                el = time.time() - t0
                # incremental write
                results.sort(key=lambda r: r["id"])
                with open(output_path, "w") as f:
                    for r in results:
                        f.write(json.dumps(r) + "\n")
                print(f"[{done}/{len(problems)}] elapsed={el:6.1f}s ({done/max(el,0.01):.1f}/s)", flush=True)

    results.sort(key=lambda r: r["id"])
    with open(output_path, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    by_cat = {}
    for r in results:
        c = r["category"]
        bc = by_cat.setdefault(c, Counter())
        bc["total"] += 1
        if r["verified"]: bc["verified"] += 1
        elif r["prediction"] is None: bc["unsolved"] += 1
        else: bc["wrong"] += 1

    print(f"\n=== Summary ({output_path}) ===")
    print(f"{'Category':<22} {'Total':>6} {'Verified':>10} {'Wrong':>8} {'Unsolved':>10}")
    for cat, c in sorted(by_cat.items()):
        print(f"{cat:<22} {c['total']:>6} {c['verified']:>10} {c['wrong']:>8} {c['unsolved']:>10}  ({c['verified']/c['total']*100:.1f}%)")
    print(f"Total elapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="/home/kd/Desktop/proj/kaggle/nemotron_data/crypto_solver/all_cryptarithm.jsonl")
    p.add_argument("--output", default="/home/kd/Desktop/proj/kaggle/nemotron_data/crypto_solver/solver_v5_predictions.jsonl")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 8)
    p.add_argument("--budget", type=int, default=30)
    args = p.parse_args()
    run(Path(args.input), Path(args.output), args.workers, args.budget)
