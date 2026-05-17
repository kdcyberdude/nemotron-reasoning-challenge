"""Count puzzles where examples are satisfiable under a single rule.

For each puzzle, try (rule, bijection) under STANDARD arithmetic + small set of
transforms. Count how many puzzles have ≥1 bijection satisfying examples under
some standard rule. This tells us how many puzzles have a "consistent" arithmetic
interpretation of their examples, regardless of whether the query+gold match.
"""
from __future__ import annotations
import sys
import json
import time
from pathlib import Path
from itertools import product

import pandas as pd
import z3

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cryptag.parse import parse_puzzle  # noqa: E402

OP_FUNCS = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "abs_diff": lambda a, b: abs(a - b),
    "rev_sub": lambda a, b: b - a,
    "mul": lambda a, b: a * b,
    "concat": lambda a, b: int(f"{a}{b}"),
    "reverse_concat": lambda a, b: int(f"{b}{a}"),
}
EX_OP_SEMS = list(OP_FUNCS.keys())
TRANSFORMS = [(False, False, False), (True, True, False), (False, True, False), (False, False, True)]


def _z3_value(syms_list, zsyms, reverse):
    if reverse:
        syms_list = list(reversed(syms_list))
    total = z3.IntVal(0)
    for sy in syms_list:
        total = total * 10 + zsyms[sy]
    return total


def _z3_op_expr(a_val, b_val, sem, len_a, len_b):
    if sem == "add": return a_val + b_val
    if sem == "sub": return a_val - b_val
    if sem == "abs_diff":
        d = a_val - b_val
        return z3.If(d >= 0, d, -d)
    if sem == "rev_sub": return b_val - a_val
    if sem == "mul": return a_val * b_val
    if sem == "concat": return a_val * (10 ** len_b) + b_val
    if sem == "reverse_concat": return b_val * (10 ** len_a) + a_val
    return None


def check_satisfiable(p, syms, rev_ops, rev_res, drop_lz, op_sem_dict, timeout_ms=600):
    s = z3.Solver()
    s.set("timeout", timeout_ms)
    zsyms = {sy: z3.Int(f"d_{i}") for i, sy in enumerate(syms)}
    for v in zsyms.values():
        s.add(v >= 0, v <= 9)
    s.add(z3.Distinct(*zsyms.values()))
    for eq in p.examples:
        sem = op_sem_dict.get(eq.operator)
        if sem is None: return False
        a_val = _z3_value(list(eq.operands_sym[0]), zsyms, rev_ops)
        b_val = _z3_value(list(eq.operands_sym[1]), zsyms, rev_ops)
        r_expr = _z3_op_expr(a_val, b_val, sem, len(eq.operands_sym[0]), len(eq.operands_sym[1]))
        if r_expr is None: return False
        if rev_res:
            rhs_target = _z3_value(list(reversed(eq.rhs_sym)), zsyms, False)
        else:
            rhs_target = _z3_value(list(eq.rhs_sym), zsyms, False)
        s.add(r_expr == rhs_target, r_expr >= 0)
        if not drop_lz and len(eq.rhs_sym) > 1:
            s.add(rhs_target >= 10 ** (len(eq.rhs_sym) - 1))
    return s.check() == z3.sat


def main():
    splits = json.load(open("cryptarithm_guess_plan/data/splits/guess_splits.json"))
    all_ids = splits["guess_train"] + splits["guess_val"] + splits["guess_test"]
    df = pd.read_csv("dataset/train.csv").set_index("id")

    n_total = len(all_ids)
    n_satisfiable = 0
    n_skipped = 0
    for i, pid in enumerate(all_ids):
        prompt = df.loc[pid, "prompt"]
        try:
            p = parse_puzzle(prompt)
        except Exception:
            n_skipped += 1
            continue
        syms = set()
        for eq in p.examples:
            for chunk in eq.operands_sym:
                syms |= set(chunk)
            syms |= set(eq.rhs_sym)
        for chunk in p.query.operands_sym:
            syms |= set(chunk)
        syms = sorted(syms)
        if len(syms) > 10 or p.query.operator is None:
            n_skipped += 1
            continue
        ex_ops = sorted({eq.operator for eq in p.examples})
        qop = p.query.operator
        found = False
        for tx in TRANSFORMS:
            if found: break
            for choice in product(*[EX_OP_SEMS for _ in ex_ops]):
                op_sem_dict = dict(zip(ex_ops, choice))
                op_sem_dict[qop] = "add"
                if check_satisfiable(p, syms, *tx, op_sem_dict, timeout_ms=500):
                    found = True
                    break
        if found:
            n_satisfiable += 1
        print(f"[{i+1:3}/{n_total}] {pid} satisfiable={found}", flush=True)
    print(f"Satisfiable: {n_satisfiable}/{n_total - n_skipped} non-skipped = "
          f"{100*n_satisfiable/(n_total - n_skipped):.1f}%")


if __name__ == "__main__":
    main()
