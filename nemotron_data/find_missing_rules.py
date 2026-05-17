#!/usr/bin/env python3
"""
For the 253 gold-only problems (no Python function yet), find the rule/function
that maps input examples → outputs AND query → gold answer.

Uses:
  - investigators/cryptarithm_deduce.py  for cryptarithm_deduce (171)
  - investigators/bit_manipulation.py    for bit_manipulation (30)
  - cryptarithm_guess_plan/cryptag/solver_v3.py  for cryptarithm_guess (51)
  - eqnum brute-force                    for equation_numeric_deduce (1)

Output: nemotron_data/rules_found.jsonl
  Each line: {id, category, gold, answer_computed, rule, verified, method}
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path

REPO = Path("/home/kd/Desktop/proj/kaggle/nemotron")
DATA = Path("/home/kd/Desktop/proj/kaggle/nemotron_data")
PROB_DIR = REPO / "dataset/huikang-upstream/investigators/problems"
COMBINED = DATA / "final_combined_predictions.jsonl"
OUT = DATA / "rules_found.jsonl"

# ── add investigator + plan dirs to path ──────────────────────────────────────
sys.path.insert(0, str(REPO / "dataset/huikang-upstream/investigators"))
sys.path.insert(0, str(REPO / "cryptarithm_guess_plan"))
sys.path.insert(0, str(REPO / "equation_numeric_guess_plan"))

import cryptarithm_deduce as cd_inv
import bit_manipulation   as bm_inv

# ── identify the 253 gold-only problems ──────────────────────────────────────
GOLD_SOURCES = {"problem_file_gold", "failed_predictions_gold",
                "investigation_file", "investigation_file_manual"}

gold_only = []
with COMBINED.open() as f:
    for line in f:
        d = json.loads(line)
        if d.get("source", "") in GOLD_SOURCES:
            gold_only.append(d)

print(f"Gold-only problems to solve: {len(gold_only)}")
from collections import Counter
print("By category:", dict(Counter(d["category"] for d in gold_only).most_common()))


# ─────────────────────────────────────────────────────────────────────────────
# Solver 1: cryptarithm_deduce via investigator
# ─────────────────────────────────────────────────────────────────────────────
def solve_cryptarithm_deduce(prob: dict, gold: str) -> dict:
    result = cd_inv.solve_problem(prob)
    if result is None or result[0] is None:
        return {"answer_computed": None, "rule": None, "verified": False, "method": "cd_investigator_fail"}
    ans, (mapping, op_assign) = result
    rule = {"mapping": {k: v for k, v in mapping.items()},
            "op_assign": {k: v for k, v in op_assign.items()}}
    return {"answer_computed": ans, "rule": rule, "verified": (ans == gold), "method": "cd_investigator"}


# ─────────────────────────────────────────────────────────────────────────────
# Solver 2: bit_manipulation via investigator
# ─────────────────────────────────────────────────────────────────────────────
def solve_bit_manipulation(prob: dict, gold: str) -> dict:
    result = bm_inv.solve_problem(prob)
    if result is None:
        return {"answer_computed": None, "rule": None, "verified": False, "method": "bm_investigator_fail"}
    ans, rule_desc, depth = result
    return {"answer_computed": ans, "rule": {"description": rule_desc, "depth": depth},
            "verified": (ans == gold), "method": "bm_investigator"}


# ─────────────────────────────────────────────────────────────────────────────
# Solver 3: cryptarithm_guess via solver_v3
# ─────────────────────────────────────────────────────────────────────────────
def solve_cryptarithm_guess(prob: dict, gold: str) -> dict:
    try:
        from cryptag.solver_v3 import solve, SolveResult
        result: SolveResult = solve(prob["prompt"], time_budget_s=30.0)
        ans = result.answer
        rule = result.rule
        if ans is None:
            return {"answer_computed": None, "rule": None, "verified": False,
                    "method": f"cg_solver_v3_{result.outcome.name}"}
        return {"answer_computed": ans, "rule": rule,
                "verified": (ans == gold), "method": f"cg_solver_v3_{result.outcome.name}"}
    except Exception as e:
        return {"answer_computed": None, "rule": None, "verified": False,
                "method": f"cg_solver_v3_error:{e}"}


# ─────────────────────────────────────────────────────────────────────────────
# Solver 4: equation_numeric_deduce — brute force op discovery
# ─────────────────────────────────────────────────────────────────────────────
def solve_equation_numeric_deduce(prob: dict, gold: str) -> dict:
    examples = prob["examples"]
    query = prob["question"]

    # parse: "AB op CD" where op is a single char, values are integers
    def parse_expr(s):
        lv, op, rv = s[:2], s[2], s[3:]
        return int(lv), op, int(rv)

    pairs = []
    for ex in examples:
        lv, op, rv = parse_expr(ex["input_value"])
        out = int(ex["output_value"])
        pairs.append((lv, op, rv, out))

    qlv, qop, qrv = parse_expr(query)

    def rev(n): return int(str(n)[::-1])

    candidates = [
        ("add",          lambda a, b: a + b),
        ("abs_diff",     lambda a, b: abs(a - b)),
        ("mul",          lambda a, b: a * b),
        ("rev_mul_rev",  lambda a, b: rev(rev(a) * rev(b))),
        ("add_rev",      lambda a, b: rev(a + b)),
        ("mul_rev",      lambda a, b: rev(a * b)),
        ("rev_add_rev",  lambda a, b: rev(rev(a) + rev(b))),
        ("rev_sub_rev",  lambda a, b: abs(rev(a) - rev(b))),
        ("sub",          lambda a, b: abs(a - b)),
        ("concat",       lambda a, b: int(f"{a}{b}")),
        ("rev_concat",   lambda a, b: int(f"{b}{a}")),
        ("first_add",    lambda a, b: (a // 10) + (b // 10)),
        ("first_add_rev",lambda a, b: rev((a // 10) + (b // 10))),
    ]

    # each op char may have its own function — group by op char
    from itertools import product as iproduct
    op_chars = list({op for _, op, _, _ in pairs} | {qop})
    per_op = {oc: [] for oc in op_chars}
    for lv, op, rv, out in pairs:
        per_op[op].append((lv, rv, out))

    # find consistent candidate per op_char
    valid_per_op = {oc: [] for oc in op_chars}
    for oc in op_chars:
        for name, fn in candidates:
            if all(_safe_eq(fn(lv, rv), out) for lv, rv, out in per_op.get(oc, [])):
                valid_per_op[oc].append((name, fn))

    if not valid_per_op.get(qop):
        return {"answer_computed": None, "rule": None, "verified": False, "method": "eqnum_no_rule"}

    for name, fn in valid_per_op[qop]:
        try:
            ans = str(fn(qlv, qrv))
            if ans == gold:
                rule = {oc: [n for n, _ in valid_per_op[oc]] for oc in op_chars}
                return {"answer_computed": ans, "rule": {"op_functions": rule, "query_op": name},
                        "verified": True, "method": "eqnum_brute"}
        except Exception:
            continue

    # return best guess
    name, fn = valid_per_op[qop][0]
    try:
        ans = str(fn(qlv, qrv))
    except Exception:
        ans = None
    rule = {oc: [n for n, _ in valid_per_op[oc]] for oc in op_chars}
    return {"answer_computed": ans, "rule": {"op_functions": rule, "query_op": name},
            "verified": (ans == gold), "method": "eqnum_brute"}


def _safe_eq(val, expected):
    try:
        return val is not None and str(int(val)) == str(expected)
    except Exception:
        return False


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
SOLVERS = {
    "cryptarithm_deduce":     solve_cryptarithm_deduce,
    "bit_manipulation":       solve_bit_manipulation,
    "cryptarithm_guess":      solve_cryptarithm_guess,
    "equation_numeric_deduce": solve_equation_numeric_deduce,
}

results = []
n_verified = 0
n_fail = 0

for i, rec in enumerate(gold_only):
    pid = rec["id"]
    cat = rec["category"]
    gold = rec.get("gold", rec.get("answer", ""))

    prob_path = PROB_DIR / f"{pid}.jsonl"
    prob = json.loads(prob_path.read_text())

    solver = SOLVERS.get(cat)
    if solver is None:
        out = {"answer_computed": None, "rule": None, "verified": False, "method": "no_solver"}
    else:
        t0 = time.monotonic()
        out = solver(prob, gold)
        out["elapsed"] = round(time.monotonic() - t0, 2)

    row = {"id": pid, "category": cat, "gold": gold, **out}
    results.append(row)

    if out["verified"]:
        n_verified += 1
        print(f"[{i+1}/{len(gold_only)}] OK  {pid}  rule={str(out.get('rule',''))[:60]}")
    else:
        n_fail += 1
        if (i + 1) % 20 == 0 or not out["verified"]:
            print(f"[{i+1}/{len(gold_only)}] FAIL {pid}  computed={out.get('answer_computed')}  gold={gold}")

print(f"\nVerified: {n_verified}/{len(gold_only)}   Failed: {n_fail}")
by_cat = Counter((r["category"], r["verified"]) for r in results)
print("By category:")
for cat in ["cryptarithm_deduce","cryptarithm_guess","bit_manipulation","equation_numeric_deduce"]:
    ok  = by_cat.get((cat, True), 0)
    bad = by_cat.get((cat, False), 0)
    print(f"  {cat:<35} verified={ok}  failed={bad}")

with OUT.open("w") as f:
    for r in results:
        f.write(json.dumps(r) + "\n")
print(f"\nWritten to {OUT}")
