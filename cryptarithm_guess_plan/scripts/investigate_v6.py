"""Investigation v6: BRUTE FORCE bijections, then test all rules per bijection.

For puzzles with ≤10 symbols, enumerate all 10!/(10-n)! permutations.
For each bijection, find which (rule, qsem) explain examples AND match gold.

This avoids Z3's "unknown" results on nonlinear arithmetic.

For 10 symbols: 10! = 3.6M perms. For each, ~6 transforms × ~17 sems × constant
verification = manageable.
"""
from __future__ import annotations
import sys
import json
import time
from pathlib import Path
from itertools import permutations, product
from collections import defaultdict, Counter
from typing import Optional

import pandas as pd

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

ALL_SEMANTICS = list(OP_FUNCS.keys())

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


def apply_op_and_encode(a_int: int, b_int: int, op_sem: str,
                       rev_ops: bool, rev_res: bool, drop_lz: bool,
                       mapping: dict[str, int]) -> Optional[str]:
    fn = OP_FUNCS.get(op_sem)
    if fn is None: return None
    if rev_ops:
        a_int = reverse_int(a_int); b_int = reverse_int(b_int)
    try:
        r = fn(a_int, b_int)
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


def verify_examples(p, mapping, op_sem_dict, rev_ops, rev_res, drop_lz):
    """Check all examples under the rule."""
    for eq in p.examples:
        sem = op_sem_dict.get(eq.operator)
        if sem is None: return False
        try:
            a = int("".join(str(mapping[s]) for s in eq.operands_sym[0]))
            b = int("".join(str(mapping[s]) for s in eq.operands_sym[1]))
        except (KeyError, ValueError):
            return False
        encoded = apply_op_and_encode(a, b, sem, rev_ops, rev_res, drop_lz, mapping)
        if encoded != "".join(eq.rhs_sym):
            return False
    return True


def investigate_puzzle(pid, prompt, gold, time_budget_s=120.0):
    """Brute force bijection × rule × qsem."""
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
    per_op_sems = [(op, ALL_SEMANTICS) for op in ex_ops]

    hits = []

    # Iterate transforms × bijections × op_semantics
    for rev_ops, rev_res, drop_lz in TRANSFORMS:
        if time.monotonic() - t0 > time_budget_s: break
        # For each bijection, check if it works under ANY semantic combo
        for perm in permutations(range(10), n_syms):
            if time.monotonic() - t0 > time_budget_s: break
            mapping = dict(zip(syms, perm))
            # For each op combo
            for choice in product(*[s for _, s in per_op_sems]):
                op_sem_dict = dict(zip(ex_ops, choice))
                if not verify_examples(p, mapping, op_sem_dict, rev_ops, rev_res, drop_lz):
                    continue
                # Try each query semantic
                try:
                    qa = int("".join(str(mapping[s]) for s in p.query.operands_sym[0]))
                    qb = int("".join(str(mapping[s]) for s in p.query.operands_sym[1]))
                except (KeyError, ValueError):
                    continue
                for qsem in ALL_SEMANTICS:
                    pred = apply_op_and_encode(qa, qb, qsem, rev_ops, rev_res, drop_lz, mapping)
                    if pred == gold:
                        hits.append({
                            "rev_ops": rev_ops, "rev_res": rev_res, "drop_lz": drop_lz,
                            "op_sem_examples": dict(op_sem_dict),
                            "qop_sem": qsem,
                            "mapping": mapping,
                        })
                        break  # one per bijection×op_combo

    return {
        "id": pid,
        "gold": gold,
        "n_syms": n_syms,
        "ex_ops": ex_ops,
        "qop": qop,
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
    for i, pid in enumerate(all_ids):
        prompt = df.loc[pid, "prompt"]
        gold = df.loc[pid, "answer"]
        r = investigate_puzzle(pid, prompt, gold, time_budget_s=time_budget)
        results.append(r)
        if r.get("n_hits", 0) > 0:
            n_hits += 1
        print(f"[{i+1:3}/{len(all_ids)}] {r['id']} syms={r.get('n_syms','?')} hits={r.get('n_hits',0)} {r.get('elapsed_s',0):.1f}s")

    print()
    print(f"Final: {n_hits}/{len(all_ids)} = {100*n_hits/len(all_ids):.1f}% (total {time.monotonic()-t0:.0f}s)")

    out = "cryptarithm_guess_plan/data/investigation_v6.jsonl"
    with open(out, "w") as f:
        for r in results:
            f.write(json.dumps(r, default=str) + "\n")

    # Stats
    tx_count = Counter(); qsem_count = Counter(); op_sem_count = Counter()
    for r in results:
        if r.get("first_hit"):
            h = r["first_hit"]
            tx_count[(h["rev_ops"], h["rev_res"], h["drop_lz"])] += 1
            qsem_count[h["qop_sem"]] += 1
            for op, sem in h["op_sem_examples"].items():
                op_sem_count[f"{op}={sem}"] += 1
    print()
    print("Transform distribution:")
    for t, c in tx_count.most_common(): print(f"  {c}: rev_ops={t[0]}, rev_res={t[1]}, drop_lz={t[2]}")
    print()
    print("Query-op semantics:")
    for q, c in qsem_count.most_common(20): print(f"  {c}: {q}")
    print()
    print("Example-op semantics:")
    for s, c in op_sem_count.most_common(40): print(f"  {c}: {s}")


if __name__ == "__main__":
    main()
