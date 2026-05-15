"""Investigation v4: smart prioritization, faster Z3, more comprehensive grammar.

Key optimizations:
1. PRIORITY ORDERING: try the most-common rules first (no transform, then rev_ops/rev_res, etc.)
2. EARLY EXIT: if a rule with bijection×gold match is found, record it but keep going
3. Z3 reuse: avoid redundant calls
4. Per-puzzle rich logging for analysis
"""
from __future__ import annotations
import sys
import json
import time
from pathlib import Path
from itertools import product
from dataclasses import dataclass
from typing import Optional

import pandas as pd
import z3

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cryptag.parse import parse_puzzle, ParsedPuzzle  # noqa: E402


OP_FUNCS = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "abs_diff": lambda a, b: abs(a - b),
    "rev_sub": lambda a, b: b - a,
    "mul": lambda a, b: a * b,
    "floordiv": lambda a, b: None if b == 0 else a // b,
    "mod": lambda a, b: None if b == 0 else a % b,
    "concat": lambda a, b: int(f"{a}{b}"),
    "reverse_concat": lambda a, b: int(f"{b}{a}"),
    "add+1": lambda a, b: a + b + 1,
    "add-1": lambda a, b: a + b - 1,
    "sub+1": lambda a, b: a - b + 1,
    "sub-1": lambda a, b: a - b - 1,
    "mul+1": lambda a, b: a * b + 1,
    "mul-1": lambda a, b: a * b - 1,
    "min": min,
    "max": max,
    "lt": lambda a, b: 1 if a < b else 0,
    "gt": lambda a, b: 1 if a > b else 0,
}


# PRIORITY-ORDERED variants: most-common first
OP_VARIANTS = {
    "+": ["add", "concat", "reverse_concat", "abs_diff", "sub", "rev_sub", "mul",
          "add+1", "add-1"],
    "-": ["sub", "abs_diff", "rev_sub", "add", "sub-1", "sub+1", "min", "max"],
    "*": ["mul", "concat", "reverse_concat", "add", "abs_diff", "mul+1", "mul-1"],
    "/": ["floordiv", "mod", "sub", "abs_diff"],
    "%": ["mod", "floordiv", "sub", "abs_diff"],
    "|": ["concat", "reverse_concat", "add", "max", "abs_diff", "mul"],
    "&": ["min", "abs_diff", "sub", "mul", "add"],
    "^": ["concat", "reverse_concat", "add", "abs_diff", "sub", "mul"],
    "<": ["min", "concat", "reverse_concat", "max", "abs_diff", "sub", "add", "mul"],
    ">": ["max", "concat", "reverse_concat", "min", "abs_diff", "sub", "add", "mul"],
}


# Try transforms in priority order: most common first.
TRANSFORMS_PRIORITY = [
    (False, False, False),  # No transform — most common
    (False, True, False),   # rev_result only
    (True, True, False),    # rev_ops + rev_result (huikang's common)
    (True, False, False),   # rev_ops only
    (False, False, True),   # drop_lz only
    (False, True, True),
    (True, True, True),
    (True, False, True),
]


def reverse_int(n):
    if n < 0:
        return -int(str(-n)[::-1])
    return int(str(n)[::-1])


# ---------------------- Z3 ----------------------

def _z3_value(syms_list, zsyms, reverse):
    if reverse:
        syms_list = list(reversed(syms_list))
    total = z3.IntVal(0)
    for sy in syms_list:
        total = total * 10 + zsyms[sy]
    return total


def _make_constraint(eq, zsyms, rev_ops, rev_res, drop_lz, sem):
    """Returns the Z3 constraint encoding `apply(a, b) == decode(rhs)`. None on unsupported."""
    a_syms = list(eq.operands_sym[0])
    b_syms = list(eq.operands_sym[1])
    rhs_syms = list(eq.rhs_sym)
    rhs_len = len(rhs_syms)

    a_val = _z3_value(a_syms, zsyms, rev_ops)
    b_val = _z3_value(b_syms, zsyms, rev_ops)

    if sem == "add":
        r = a_val + b_val
    elif sem == "sub":
        r = a_val - b_val
    elif sem == "abs_diff":
        d = a_val - b_val
        r = z3.If(d >= 0, d, -d)
    elif sem == "rev_sub":
        r = b_val - a_val
    elif sem == "mul":
        r = a_val * b_val
    elif sem == "floordiv":
        r = z3.If(b_val == 0, z3.IntVal(-1), a_val / b_val)
    elif sem == "mod":
        r = z3.If(b_val == 0, z3.IntVal(-1), a_val % b_val)
    elif sem == "concat":
        r = a_val * (10 ** len(b_syms)) + b_val
    elif sem == "reverse_concat":
        r = b_val * (10 ** len(a_syms)) + a_val
    elif sem == "add+1":
        r = a_val + b_val + 1
    elif sem == "add-1":
        r = a_val + b_val - 1
    elif sem == "sub+1":
        r = a_val - b_val + 1
    elif sem == "sub-1":
        r = a_val - b_val - 1
    elif sem == "mul+1":
        r = a_val * b_val + 1
    elif sem == "mul-1":
        r = a_val * b_val - 1
    elif sem == "min":
        r = z3.If(a_val <= b_val, a_val, b_val)
    elif sem == "max":
        r = z3.If(a_val >= b_val, a_val, b_val)
    elif sem == "lt":
        r = z3.If(a_val < b_val, 1, 0)
    elif sem == "gt":
        r = z3.If(a_val > b_val, 1, 0)
    else:
        return None

    # RHS target
    if rev_res:
        rhs_target = _z3_value(list(reversed(rhs_syms)), zsyms, False)
    else:
        rhs_target = _z3_value(rhs_syms, zsyms, False)

    # Constraint: r == rhs_target. Plus r >= 0.
    # Length constraint if not drop_lz
    constraints = [r == rhs_target, r >= 0]
    if not drop_lz and rhs_len > 1:
        constraints.append(rhs_target >= 10 ** (rhs_len - 1))
        # Upper bound: rhs_target < 10**rhs_len (auto by symbol encoding)
    return constraints


def enumerate_bijections_z3(p, syms, rev_ops, rev_res, drop_lz, op_sem_dict,
                            max_models=20, timeout_ms=2000):
    """Enumerate bijections (mapping dicts) satisfying examples under rule."""
    zsyms = {sy: z3.Int(f"d_{i}") for i, sy in enumerate(syms)}
    s = z3.Solver()
    s.set("timeout", timeout_ms)
    for v in zsyms.values():
        s.add(v >= 0, v <= 9)
    s.add(z3.Distinct(*zsyms.values()))
    for eq in p.examples:
        sem = op_sem_dict.get(eq.operator)
        if sem is None:
            return []
        c = _make_constraint(eq, zsyms, rev_ops, rev_res, drop_lz, sem)
        if c is None:
            return []
        for ci in c:
            s.add(ci)
    models = []
    while len(models) < max_models:
        chk = s.check()
        if chk != z3.sat:
            break
        m = s.model()
        mapping = {}
        for i, sy in enumerate(syms):
            v = m[z3.Int(f"d_{i}")]
            mapping[sy] = v.as_long() if v is not None else 0
        models.append(mapping)
        # Block
        s.add(z3.Or(*[z3.Int(f"d_{i}") != mapping[sy] for i, sy in enumerate(syms)]))
    return models


def collect_symbols(p):
    s = set()
    for eq in p.examples:
        for chunk in eq.operands_sym:
            s |= set(chunk)
        s |= set(eq.rhs_sym)
    for chunk in p.query.operands_sym:
        s |= set(chunk)
    return s


def compute_query(p, mapping, rev_ops, rev_res, drop_lz, op_sem_dict):
    qop = p.query.operator
    sem = op_sem_dict.get(qop)
    if sem is None: return None
    fn = OP_FUNCS.get(sem)
    if fn is None: return None
    try:
        a = int("".join(str(mapping[s]) for s in p.query.operands_sym[0]))
        b = int("".join(str(mapping[s]) for s in p.query.operands_sym[1]))
    except (KeyError, ValueError):
        return None
    if rev_ops:
        a = reverse_int(a)
        b = reverse_int(b)
    try:
        r = fn(a, b)
    except Exception:
        return None
    if r is None or r < 0:
        return None
    if rev_res:
        r = reverse_int(r)
    if r < 0:
        return None
    s_ = str(r)
    if drop_lz:
        s_ = s_.lstrip("0") or "0"
    inv = {v: k for k, v in mapping.items()}
    try:
        return "".join(inv[int(d)] for d in s_)
    except KeyError:
        return None


def investigate_puzzle(pid, prompt, gold, time_budget_s=120.0):
    """Try every rule until time runs out. Record all that produce gold."""
    t0 = time.monotonic()
    try:
        p = parse_puzzle(prompt)
    except Exception as e:
        return {"id": pid, "error": f"parse: {e}"}
    syms = sorted(collect_symbols(p))
    if len(syms) > 10:
        return {"id": pid, "n_syms": len(syms), "skip_reason": "too_many_syms"}
    if p.query.operator is None:
        return {"id": pid, "n_syms": len(syms), "skip_reason": "no_query_op"}

    ops_in_p = sorted({eq.operator for eq in p.examples} | {p.query.operator})
    per_op_variants = []
    for op in ops_in_p:
        v = OP_VARIANTS.get(op, [])
        if not v:
            return {"id": pid, "skip_reason": f"no_variants_for_{op}"}
        per_op_variants.append((op, v))

    hits = []
    rules_tested = 0
    rules_with_bijection = 0
    bijections_total = 0
    n_gold_rules = 0
    n_gold_bijections = 0

    # Iterate transforms in priority order
    for rev_ops, rev_res, drop_lz in TRANSFORMS_PRIORITY:
        if time.monotonic() - t0 > time_budget_s:
            break
        # Iterate operator semantics combinations
        for choice in product(*[v for _, v in per_op_variants]):
            if time.monotonic() - t0 > time_budget_s:
                break
            op_sem_dict = dict(zip([op for op, _ in per_op_variants], choice))
            rules_tested += 1
            bs = enumerate_bijections_z3(p, syms, rev_ops, rev_res, drop_lz,
                                          op_sem_dict, max_models=10, timeout_ms=1500)
            if not bs:
                continue
            rules_with_bijection += 1
            bijections_total += len(bs)
            rule_gold_count = 0
            example_mapping = None
            for mapping in bs:
                pred = compute_query(p, mapping, rev_ops, rev_res, drop_lz, op_sem_dict)
                if pred == gold:
                    rule_gold_count += 1
                    if example_mapping is None:
                        example_mapping = mapping
            if rule_gold_count > 0:
                n_gold_rules += 1
                n_gold_bijections += rule_gold_count
                hits.append({
                    "rev_ops": rev_ops, "rev_res": rev_res, "drop_lz": drop_lz,
                    "op_semantics": list(op_sem_dict.items()),
                    "n_bijections": len(bs),
                    "n_gold_bijections": rule_gold_count,
                    "example_mapping": example_mapping,
                })

    return {
        "id": pid,
        "gold": gold,
        "n_syms": len(syms),
        "n_examples": len(p.examples),
        "ops_in_puzzle": ops_in_p,
        "query_op": p.query.operator,
        "rules_tested": rules_tested,
        "rules_with_bijection": rules_with_bijection,
        "bijections_total": bijections_total,
        "n_gold_rules": n_gold_rules,
        "n_gold_bijections": n_gold_bijections,
        "elapsed_s": time.monotonic() - t0,
        "hits": hits,
    }


def main():
    splits = json.load(open("cryptarithm_guess_plan/data/splits/guess_splits.json"))
    all_ids = splits["guess_train"] + splits["guess_val"] + splits["guess_test"]
    df = pd.read_csv("dataset/train.csv").set_index("id")

    # Allow override via CLI for testing
    if len(sys.argv) > 1:
        time_budget = float(sys.argv[1])
    else:
        time_budget = 120.0

    n_total = len(all_ids)
    results = []
    n_gold = 0
    n_consistent = 0
    t_total = time.monotonic()
    for i, pid in enumerate(all_ids):
        prompt = df.loc[pid, "prompt"]
        gold = df.loc[pid, "answer"]
        r = investigate_puzzle(pid, prompt, gold, time_budget_s=time_budget)
        results.append(r)
        if r.get("n_gold_bijections", 0) > 0:
            n_gold += 1
        if r.get("rules_with_bijection", 0) > 0:
            n_consistent += 1
        print(
            f"[{i+1:3}/{n_total}] {r['id']} syms={r.get('n_syms','?')} "
            f"rules={r.get('rules_tested',0):>3} biject={r.get('bijections_total',0):>3} "
            f"gold_rules={r.get('n_gold_rules',0)} "
            f"gold_bi={r.get('n_gold_bijections',0)} "
            f"({r.get('elapsed_s', 0):.1f}s)"
        )

    print()
    print(f"Final: gold-rule found: {n_gold}/{n_total} = {100*n_gold/n_total:.1f}%, "
          f"any rule fits: {n_consistent}/{n_total} = {100*n_consistent/n_total:.1f}%")

    out_path = "cryptarithm_guess_plan/data/investigation_v4.jsonl"
    with open(out_path, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
