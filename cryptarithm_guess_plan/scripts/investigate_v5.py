"""Investigation v5: per-operator semantic enumeration + smart sharing.

Strategy:
1. For each puzzle, group examples by operator char.
2. For each group, INDEPENDENTLY determine plausible semantics.
   - Try standard: add, sub, abs_diff, mul, concat, reverse_concat
   - Try transforms applied uniformly (rev_ops, rev_res, both)
   - Try off-by-1 variants
3. Combine the per-group results and find a consistent digit map via Z3.
4. For the QUERY operator (which doesn't appear in examples), try all semantics
   against gold.

This decouples the rule grammar from the per-puzzle search.
"""
from __future__ import annotations
import sys
import json
import time
from pathlib import Path
from itertools import product
from collections import defaultdict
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


# Operator semantics that we'll try for any op_char
ALL_SEMANTICS = [
    "add", "sub", "abs_diff", "rev_sub", "mul",
    "concat", "reverse_concat",
    "add+1", "add-1", "sub+1", "sub-1", "mul+1", "mul-1",
    "floordiv", "mod", "min", "max",
]


# Transforms in priority order
TRANSFORMS = [
    (False, False, False),  # most common
    (True, True, False),    # rev_ops+rev_res (huikang's common)
    (False, True, False),   # rev_res only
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


def collect_symbols(p):
    s = set()
    for eq in p.examples:
        for chunk in eq.operands_sym:
            s |= set(chunk)
        s |= set(eq.rhs_sym)
    for chunk in p.query.operands_sym:
        s |= set(chunk)
    return s


def _z3_value(syms_list, zsyms, reverse):
    if reverse:
        syms_list = list(reversed(syms_list))
    total = z3.IntVal(0)
    for sy in syms_list:
        total = total * 10 + zsyms[sy]
    return total


def _z3_op_expr(a_val, b_val, sem, len_a, len_b):
    """Build Z3 expression for op(a, b) under sem."""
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


def find_op_semantic_for_group(group: list, syms: list,
                                rev_ops: bool, rev_res: bool, drop_lz: bool,
                                timeout_ms: int = 1000) -> list[str]:
    """For a list of (a_syms, b_syms, rhs_syms) examples sharing one op_char,
    return the list of semantics under which a bijection EXISTS.
    """
    valid_semantics = []
    for sem in ALL_SEMANTICS:
        s = z3.Solver()
        s.set("timeout", timeout_ms)
        zsyms = {sy: z3.Int(f"d_{i}") for i, sy in enumerate(syms)}
        for v in zsyms.values():
            s.add(v >= 0, v <= 9)
        s.add(z3.Distinct(*zsyms.values()))
        all_ok = True
        for (a_syms, b_syms, rhs_syms) in group:
            a_val = _z3_value(list(a_syms), zsyms, rev_ops)
            b_val = _z3_value(list(b_syms), zsyms, rev_ops)
            r_expr = _z3_op_expr(a_val, b_val, sem, len(a_syms), len(b_syms))
            if r_expr is None:
                all_ok = False; break
            if rev_res:
                rhs_target = _z3_value(list(reversed(rhs_syms)), zsyms, False)
            else:
                rhs_target = _z3_value(list(rhs_syms), zsyms, False)
            s.add(r_expr == rhs_target, r_expr >= 0)
            if not drop_lz and len(rhs_syms) > 1:
                s.add(rhs_target >= 10 ** (len(rhs_syms) - 1))
        if not all_ok:
            continue
        if s.check() == z3.sat:
            valid_semantics.append(sem)
    return valid_semantics


def build_full_solver(p, syms, rev_ops, rev_res, drop_lz, op_sem_dict, timeout_ms=2000):
    """Build Z3 solver with all examples constrained under op_sem_dict."""
    s = z3.Solver()
    s.set("timeout", timeout_ms)
    zsyms = {sy: z3.Int(f"d_{i}") for i, sy in enumerate(syms)}
    for v in zsyms.values():
        s.add(v >= 0, v <= 9)
    s.add(z3.Distinct(*zsyms.values()))
    for eq in p.examples:
        sem = op_sem_dict.get(eq.operator)
        if sem is None:
            return None, None
        a_val = _z3_value(list(eq.operands_sym[0]), zsyms, rev_ops)
        b_val = _z3_value(list(eq.operands_sym[1]), zsyms, rev_ops)
        r_expr = _z3_op_expr(a_val, b_val, sem, len(eq.operands_sym[0]), len(eq.operands_sym[1]))
        if r_expr is None: return None, None
        if rev_res:
            rhs_target = _z3_value(list(reversed(eq.rhs_sym)), zsyms, False)
        else:
            rhs_target = _z3_value(list(eq.rhs_sym), zsyms, False)
        s.add(r_expr == rhs_target, r_expr >= 0)
        if not drop_lz and len(eq.rhs_sym) > 1:
            s.add(rhs_target >= 10 ** (len(eq.rhs_sym) - 1))
    return s, zsyms


def enumerate_bijections(s, zsyms, syms, max_models=30):
    """Enumerate bijections from a configured solver."""
    if s is None:
        return []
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


def compute_query(p, mapping, rev_ops, rev_res, drop_lz, qop_sem):
    qop = p.query.operator
    fn = OP_FUNCS.get(qop_sem)
    if fn is None: return None
    try:
        a = int("".join(str(mapping[s]) for s in p.query.operands_sym[0]))
        b = int("".join(str(mapping[s]) for s in p.query.operands_sym[1]))
    except (KeyError, ValueError):
        return None
    if rev_ops:
        a = reverse_int(a); b = reverse_int(b)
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
    s = str(r)
    if drop_lz:
        s = s.lstrip("0") or "0"
    inv = {v: k for k, v in mapping.items()}
    try:
        return "".join(inv[int(d)] for d in s)
    except KeyError:
        return None


def investigate_puzzle(pid, prompt, gold, time_budget_s=60.0):
    """Smart per-op investigation."""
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

    # Group examples by op
    by_op = defaultdict(list)
    for eq in p.examples:
        by_op[eq.operator].append((eq.operands_sym[0], eq.operands_sym[1], eq.rhs_sym))
    ex_ops = sorted(by_op.keys())
    qop = p.query.operator

    hits = []

    for tx in TRANSFORMS:
        if time.monotonic() - t0 > time_budget_s:
            break
        rev_ops, rev_res, drop_lz = tx
        # First: for each example op, find plausible semantics
        per_op_valid_sems = {}
        for op_char, group in by_op.items():
            valids = find_op_semantic_for_group(group, syms, rev_ops, rev_res, drop_lz, timeout_ms=600)
            per_op_valid_sems[op_char] = valids
        if any(not v for v in per_op_valid_sems.values()):
            continue

        # Iterate combinations of per-op semantics
        sem_combos = list(product(*[per_op_valid_sems[op] for op in ex_ops]))
        for choice in sem_combos:
            if time.monotonic() - t0 > time_budget_s:
                break
            op_sem_dict = dict(zip(ex_ops, choice))
            # Add a placeholder qop sem (any) - not used for bijection
            op_sem_dict[qop] = "add"
            s, zsyms = build_full_solver(p, syms, rev_ops, rev_res, drop_lz, op_sem_dict, timeout_ms=2000)
            if s is None: continue
            bijections = enumerate_bijections(s, zsyms, syms, max_models=20)
            if not bijections: continue
            # For each bijection, try every qop semantic
            for mapping in bijections:
                for qsem in ALL_SEMANTICS:
                    pred = compute_query(p, mapping, rev_ops, rev_res, drop_lz, qsem)
                    if pred == gold:
                        hits.append({
                            "rev_ops": rev_ops, "rev_res": rev_res, "drop_lz": drop_lz,
                            "op_sem_examples": dict(op_sem_dict),
                            "qop_sem": qsem,
                            "mapping": mapping,
                        })
                        break  # one qsem per bijection

    return {
        "id": pid,
        "gold": gold,
        "n_syms": len(syms),
        "ex_ops": ex_ops,
        "qop": qop,
        "n_hits": len(hits),
        "elapsed_s": time.monotonic() - t0,
        "first_hit": hits[0] if hits else None,
        "all_hits": hits[:10],  # cap
    }


def main():
    splits = json.load(open("cryptarithm_guess_plan/data/splits/guess_splits.json"))
    all_ids = splits["guess_train"] + splits["guess_val"] + splits["guess_test"]
    df = pd.read_csv("dataset/train.csv").set_index("id")

    time_budget = float(sys.argv[1]) if len(sys.argv) > 1 else 90.0

    t0 = time.monotonic()
    results = []
    n_hits = 0
    for i, pid in enumerate(all_ids):
        prompt = df.loc[pid, "prompt"]
        gold = df.loc[pid, "answer"]
        r = investigate_puzzle(pid, prompt, gold, time_budget_s=time_budget)
        results.append(r)
        if r.get("n_hits", 0) > 0:
            n_hits += 1
        print(
            f"[{i+1:3}/{len(all_ids)}] {r['id']} syms={r.get('n_syms','?')} "
            f"hits={r.get('n_hits',0)} {r.get('elapsed_s', 0):.1f}s"
        )

    print()
    print(f"Final: {n_hits}/{len(all_ids)} = {100*n_hits/len(all_ids):.1f}% (total {time.monotonic()-t0:.0f}s)")

    out = "cryptarithm_guess_plan/data/investigation_v5.jsonl"
    with open(out, "w") as f:
        for r in results:
            f.write(json.dumps(r, default=str) + "\n")

    # Stats
    from collections import Counter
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
    for q, c in qsem_count.most_common(20):
        print(f"  {c:>3}: {q}")
    print()
    print("Example-op semantics:")
    for s, c in op_sem_count.most_common(30):
        print(f"  {c:>3}: {s}")


if __name__ == "__main__":
    main()
