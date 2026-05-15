"""Final comprehensive investigation: tests the FULL rule grammar across all 164
puzzles using Z3 with per-rule bijection enumeration.

Rules grammar:
  - Transforms: (rev_ops × rev_res × drop_lz) ∈ {0,1}^3 = 8 transforms
  - Per-op semantics: drawn from a 19-op catalog (basic + concat + off-by-1 + min/max/lt/gt)
  - Per-puzzle: a different semantic can be assigned to each op_char

Plus: special "concat fallback" — when query op is not in examples, also try
gold = a||b or gold = b||a.

This script reports:
  - Number of puzzles where any rule explains both examples AND gold
  - Distribution of winning rules (transforms × semantics × q_sem)
  - Per-puzzle hit info for downstream analysis
"""
from __future__ import annotations
import sys
import json
import time
from pathlib import Path
from itertools import product
from collections import defaultdict, Counter
from typing import Optional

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

EX_OP_SEMANTICS = ["add", "sub", "abs_diff", "rev_sub", "mul", "concat",
                    "reverse_concat", "add+1", "add-1", "sub+1", "sub-1",
                    "mul+1", "mul-1", "min", "max"]

ALL_QUERY_SEMANTICS = list(OP_FUNCS.keys())

TRANSFORMS = [
    (False, False, False),
    (True, True, False),
    (False, True, False),
    (True, False, False),
    (False, False, True),
    (False, True, True),
    (True, True, True),
    (True, False, True),
]


def reverse_int(n):
    if n < 0:
        return -int(str(-n)[::-1])
    return int(str(n)[::-1])


def collect_symbols(p):
    s = set()
    for eq in p.examples:
        for chunk in eq.operands_sym:
            s |= set(chunk)
        s |= set(eq.rhs_sym)
    for chunk in p.query.operands_sym:
        s |= set(chunk)
    return s


# ---------------------- Z3 helpers ----------------------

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
    if sem == "floordiv":
        return z3.If(b_val == 0, z3.IntVal(-1), a_val / b_val)
    if sem == "mod":
        return z3.If(b_val == 0, z3.IntVal(-1), a_val % b_val)
    if sem == "concat":
        return a_val * (10 ** len_b) + b_val
    if sem == "reverse_concat":
        return b_val * (10 ** len_a) + a_val
    if sem == "add+1": return a_val + b_val + 1
    if sem == "add-1": return a_val + b_val - 1
    if sem == "sub+1": return a_val - b_val + 1
    if sem == "sub-1": return a_val - b_val - 1
    if sem == "mul+1": return a_val * b_val + 1
    if sem == "mul-1": return a_val * b_val - 1
    if sem == "min":
        return z3.If(a_val <= b_val, a_val, b_val)
    if sem == "max":
        return z3.If(a_val >= b_val, a_val, b_val)
    if sem == "lt":
        return z3.If(a_val < b_val, 1, 0)
    if sem == "gt":
        return z3.If(a_val > b_val, 1, 0)
    return None


def find_bijections_z3(p, syms, rev_ops, rev_res, drop_lz, op_sem_dict,
                       max_models=20, timeout_ms=2000):
    """Enumerate bijections satisfying all examples under rule."""
    s = z3.Solver()
    s.set("timeout", timeout_ms)
    zsyms = {sy: z3.Int(f"d_{i}") for i, sy in enumerate(syms)}
    for v in zsyms.values():
        s.add(v >= 0, v <= 9)
    s.add(z3.Distinct(*zsyms.values()))
    for eq in p.examples:
        sem = op_sem_dict.get(eq.operator)
        if sem is None: return []
        a_val = _z3_value(list(eq.operands_sym[0]), zsyms, rev_ops)
        b_val = _z3_value(list(eq.operands_sym[1]), zsyms, rev_ops)
        r_expr = _z3_op_expr(a_val, b_val, sem,
                              len(eq.operands_sym[0]), len(eq.operands_sym[1]))
        if r_expr is None: return []
        if rev_res:
            rhs_target = _z3_value(list(reversed(eq.rhs_sym)), zsyms, False)
        else:
            rhs_target = _z3_value(list(eq.rhs_sym), zsyms, False)
        s.add(r_expr == rhs_target, r_expr >= 0)
        if not drop_lz and len(eq.rhs_sym) > 1:
            s.add(rhs_target >= 10 ** (len(eq.rhs_sym) - 1))
    models = []
    while len(models) < max_models:
        chk = s.check()
        if chk != z3.sat:
            break
        m = s.model()
        mapping = {sy: m[z3.Int(f"d_{i}")].as_long() for i, sy in enumerate(syms)}
        models.append(mapping)
        s.add(z3.Or(*[z3.Int(f"d_{i}") != mapping[sy] for i, sy in enumerate(syms)]))
    return models


def apply_op_and_encode(a_int, b_int, op_sem, rev_ops, rev_res, drop_lz, mapping):
    fn = OP_FUNCS.get(op_sem)
    if fn is None: return None
    if rev_ops:
        a_int = reverse_int(a_int); b_int = reverse_int(b_int)
    try: r = fn(a_int, b_int)
    except: return None
    if r is None or r < 0: return None
    if rev_res: r = reverse_int(r)
    if r < 0: return None
    s = str(r)
    if drop_lz: s = s.lstrip("0") or "0"
    inv = {v: k for k, v in mapping.items()}
    try: return "".join(inv[int(d)] for d in s)
    except KeyError: return None


def investigate_puzzle(pid, prompt, gold, time_budget_s=120.0):
    t0 = time.monotonic()
    try:
        p = parse_puzzle(prompt)
    except Exception as e:
        return {"id": pid, "error": f"parse: {e}"}
    syms = sorted(collect_symbols(p))
    n_syms = len(syms)
    if n_syms > 10:
        return {"id": pid, "n_syms": n_syms, "skip_reason": "too_many_syms"}
    if p.query.operator is None:
        return {"id": pid, "n_syms": n_syms, "skip_reason": "no_query_op"}

    ex_ops = sorted({eq.operator for eq in p.examples})
    qop = p.query.operator

    # Early concat-fallback check
    a_str = "".join(p.query.operands_sym[0])
    b_str = "".join(p.query.operands_sym[1])
    concat_fallback = None
    if a_str + b_str == gold:
        concat_fallback = "concat"
    elif b_str + a_str == gold:
        concat_fallback = "reverse_concat"

    hits = []

    for tx in TRANSFORMS:
        if time.monotonic() - t0 > time_budget_s: break
        rev_ops, rev_res, drop_lz = tx
        per_op_choices = [(op, EX_OP_SEMANTICS) for op in ex_ops]
        for choice in product(*[c for _, c in per_op_choices]):
            if time.monotonic() - t0 > time_budget_s: break
            op_sem_dict = dict(zip(ex_ops, choice))
            # Add placeholder qop semantic for Z3 (won't be used in bijection)
            op_sem_dict[qop] = "add"
            bs = find_bijections_z3(p, syms, rev_ops, rev_res, drop_lz, op_sem_dict,
                                     max_models=15, timeout_ms=1500)
            if not bs: continue
            for mapping in bs:
                # Try each qop semantic
                try:
                    qa = int("".join(str(mapping[s]) for s in p.query.operands_sym[0]))
                    qb = int("".join(str(mapping[s]) for s in p.query.operands_sym[1]))
                except (KeyError, ValueError):
                    continue
                for qsem in ALL_QUERY_SEMANTICS:
                    pred = apply_op_and_encode(qa, qb, qsem, rev_ops, rev_res, drop_lz, mapping)
                    if pred == gold:
                        hits.append({
                            "rev_ops": rev_ops, "rev_res": rev_res, "drop_lz": drop_lz,
                            "op_sem_examples": {k: v for k, v in op_sem_dict.items() if k != qop},
                            "qop_sem": qsem,
                            "mapping": mapping,
                        })
                        break  # one qsem per bijection
                if hits and hits[-1].get("op_sem_examples") and len(hits) > 1:
                    # Have enough; keep looking but break inner loop
                    pass

    return {
        "id": pid,
        "gold": gold,
        "n_syms": n_syms,
        "ex_ops": ex_ops,
        "qop": qop,
        "concat_fallback": concat_fallback,
        "n_hits": len(hits),
        "elapsed_s": time.monotonic() - t0,
        "first_hit": hits[0] if hits else None,
    }


def main():
    splits = json.load(open("cryptarithm_guess_plan/data/splits/guess_splits.json"))
    all_ids = splits["guess_train"] + splits["guess_val"] + splits["guess_test"]
    df = pd.read_csv("dataset/train.csv").set_index("id")
    time_budget = float(sys.argv[1]) if len(sys.argv) > 1 else 120.0

    t0 = time.monotonic()
    results = []
    n_hits = 0
    n_concat_fallback = 0
    for i, pid in enumerate(all_ids):
        prompt = df.loc[pid, "prompt"]
        gold = df.loc[pid, "answer"]
        r = investigate_puzzle(pid, prompt, gold, time_budget_s=time_budget)
        results.append(r)
        if r.get("n_hits", 0) > 0:
            n_hits += 1
        if r.get("concat_fallback"):
            n_concat_fallback += 1
        cf = r.get('concat_fallback') or '-'
        print(f"[{i+1:3}/{len(all_ids)}] {r['id']} syms={r.get('n_syms','?')} "
              f"concat_fallback={cf:<15} "
              f"hits={r.get('n_hits',0)} {r.get('elapsed_s',0):.0f}s")

    print()
    elapsed_total = time.monotonic() - t0
    print(f"Final: {n_hits}/{len(all_ids)} = {100*n_hits/len(all_ids):.1f}% rule-explainable")
    print(f"  concat_fallback (gold == a||b or b||a): {n_concat_fallback}/{len(all_ids)} = "
          f"{100*n_concat_fallback/len(all_ids):.1f}%")
    print(f"  total time: {elapsed_total:.0f}s")

    out = "cryptarithm_guess_plan/data/investigation_final.jsonl"
    with open(out, "w") as f:
        for r in results:
            f.write(json.dumps(r, default=str) + "\n")

    # Stats
    tx_count = Counter()
    qsem_count = Counter()
    op_sem_count = Counter()
    for r in results:
        if r.get("first_hit"):
            h = r["first_hit"]
            tx_count[(h["rev_ops"], h["rev_res"], h["drop_lz"])] += 1
            qsem_count[h["qop_sem"]] += 1
            for op, sem in h["op_sem_examples"].items():
                op_sem_count[f"{op}={sem}"] += 1

    print()
    print("Transform distribution:")
    for t, c in tx_count.most_common():
        print(f"  {c:>3}: rev_ops={t[0]}, rev_res={t[1]}, drop_lz={t[2]}")
    print()
    print("Query-op semantics:")
    for q, c in qsem_count.most_common(15):
        print(f"  {c:>3}: {q}")
    print()
    print("Example-op semantics (op×sem freq):")
    for s, c in op_sem_count.most_common(30):
        print(f"  {c:>3}: {s}")


if __name__ == "__main__":
    main()
