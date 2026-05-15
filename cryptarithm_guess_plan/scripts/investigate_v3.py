"""Smart investigation: uses Z3 to enumerate bijections per rule, with bounded
enumeration. Tries the OP VARIANTS in priority order based on huikang's reasoner.

The key insight: for puzzles with 9-10 distinct symbols, brute force is too
slow. Z3 with Distinct + arithmetic constraints handles ≤10 symbols efficiently.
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


# ---------------------- operator semantics ----------------------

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


# Per-op variants ordered by typical frequency in huikang's analyses
OP_VARIANTS = {
    "+": ["add", "concat", "reverse_concat", "abs_diff", "sub", "rev_sub", "mul",
          "add+1", "add-1"],
    "-": ["abs_diff", "sub", "rev_sub", "add", "sub-1", "sub+1", "min", "max"],
    "*": ["mul", "add", "concat", "reverse_concat", "abs_diff", "mul+1", "mul-1"],
    "/": ["floordiv", "mod", "sub", "abs_diff"],
    "%": ["mod", "floordiv", "sub", "abs_diff"],
    "|": ["concat", "reverse_concat", "add", "max", "abs_diff", "mul"],
    "&": ["min", "abs_diff", "sub", "mul"],
    "^": ["concat", "reverse_concat", "add", "abs_diff", "sub", "mul"],
    "<": ["min", "concat", "reverse_concat", "abs_diff", "sub", "add", "max",
          "mul"],
    ">": ["max", "concat", "reverse_concat", "abs_diff", "sub", "add", "min",
          "mul"],
}


def reverse_int(n):
    if n < 0:
        return -int(str(-n)[::-1])
    return int(str(n)[::-1])


# ---------------------- Z3 constraint builder ----------------------

def build_z3_solver(p: ParsedPuzzle, syms: list[str],
                    rev_ops: bool, rev_res: bool, drop_lz: bool,
                    op_semantics: dict[str, str],
                    distinct: bool = True,
                    timeout_ms: int = 5000) -> Optional[z3.Solver]:
    """Build a Z3 solver for the puzzle under the given rule.

    Returns the solver, or None if the rule can't be encoded (e.g., op needs
    unsupported semantic).
    """
    s = z3.Solver()
    s.set("timeout", timeout_ms)
    zsyms = {sy: z3.Int(f"d_{i}") for i, sy in enumerate(syms)}
    for v in zsyms.values():
        s.add(v >= 0, v <= 9)
    if distinct:
        s.add(z3.Distinct(*zsyms.values()))

    def _encode(syms_list, rev):
        if rev:
            syms_list = list(reversed(syms_list))
        total = z3.IntVal(0)
        for sy in syms_list:
            total = total * 10 + zsyms[sy]
        return total

    for eq in p.examples:
        if len(eq.operands_sym) != 2:
            return None
        a_syms = list(eq.operands_sym[0])
        b_syms = list(eq.operands_sym[1])
        rhs_syms = list(eq.rhs_sym)
        op_char = eq.operator
        sem = op_semantics.get(op_char)
        if sem is None:
            return None

        a_val = _encode(a_syms, rev_ops)
        b_val = _encode(b_syms, rev_ops)

        # Build computed result based on semantic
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
            return None  # unsupported in Z3

        # Encode RHS value
        rhs_dec_no_rev = _encode(rhs_syms, False)
        if rev_res:
            # The computed result has its DIGITS reversed before matching rhs.
            # i.e., reverse(r) == decode(rhs) → r == decode(rev(rhs))
            rhs_target = _encode(list(reversed(rhs_syms)), False)
        else:
            rhs_target = rhs_dec_no_rev

        s.add(r == rhs_target)
        s.add(r >= 0)
        if not drop_lz:
            rhs_len = len(rhs_syms)
            if rhs_len > 1:
                s.add(rhs_target >= 10 ** (rhs_len - 1))
            s.add(rhs_target < 10 ** rhs_len)
        # Note: drop_lz=True allows result to have leading zeros stripped,
        # so we don't enforce upper-bound length. But we still need the bijection
        # to make rhs_target valid as an int from rhs_syms (which the encoding
        # already ensures).

    return s


def enumerate_bijections_z3(p: ParsedPuzzle, syms: list[str],
                            rev_ops: bool, rev_res: bool, drop_lz: bool,
                            op_semantics: dict[str, str],
                            max_models: int = 30,
                            timeout_ms: int = 3000) -> list[dict[str, int]]:
    """Enumerate distinct bijections satisfying examples under the rule."""
    s = build_z3_solver(p, syms, rev_ops, rev_res, drop_lz, op_semantics,
                        distinct=True, timeout_ms=timeout_ms)
    if s is None:
        return []
    zsyms = {sy: z3.Int(f"d_{i}") for i, sy in enumerate(syms)}
    models = []
    while len(models) < max_models:
        chk = s.check()
        if chk != z3.sat:
            break
        m = s.model()
        # The Int names depend on idx in syms list
        mapping = {}
        for i, sy in enumerate(syms):
            v = m[z3.Int(f"d_{i}")]
            if v is None:
                mapping = None
                break
            mapping[sy] = v.as_long()
        if mapping is None:
            break
        models.append(mapping)
        # Block this model
        block = z3.Or(*[z3.Int(f"d_{i}") != mapping[sy] for i, sy in enumerate(syms)])
        s.add(block)
    return models


# ---------------------- per-puzzle investigation ----------------------

def collect_symbols(p: ParsedPuzzle) -> set[str]:
    s = set()
    for eq in p.examples:
        for chunk in eq.operands_sym:
            s |= set(chunk)
        s |= set(eq.rhs_sym)
    for chunk in p.query.operands_sym:
        s |= set(chunk)
    return s


def compute_query(p: ParsedPuzzle, mapping: dict[str, int],
                  rev_ops: bool, rev_res: bool, drop_lz: bool,
                  op_semantics: dict[str, str]) -> Optional[str]:
    qop = p.query.operator
    sem = op_semantics.get(qop)
    if sem is None:
        return None
    fn = OP_FUNCS.get(sem)
    if fn is None:
        return None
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
    s = str(r)
    if drop_lz:
        s = s.lstrip("0") or "0"
    inv = {v: k for k, v in mapping.items()}
    try:
        return "".join(inv[int(d)] for d in s)
    except KeyError:
        return None


def investigate_puzzle(pid: str, prompt: str, gold: str,
                       time_budget_s: float = 60.0,
                       max_models_per_rule: int = 30) -> dict:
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

    hits_by_rule: dict[tuple, dict] = {}
    rules_tested = 0
    rules_with_bijection = 0
    bijections_total = 0

    # Iterate over all combinations
    for rev_ops in (False, True):
        for rev_res in (False, True):
            for drop_lz in (False, True):
                for choice in product(*[v for _, v in per_op_variants]):
                    if time.monotonic() - t0 > time_budget_s:
                        break
                    op_semantics = dict(zip([op for op, _ in per_op_variants], choice))
                    rules_tested += 1
                    bijections = enumerate_bijections_z3(
                        p, syms, rev_ops, rev_res, drop_lz, op_semantics,
                        max_models=max_models_per_rule, timeout_ms=2000,
                    )
                    if not bijections:
                        continue
                    rules_with_bijection += 1
                    bijections_total += len(bijections)
                    # For each bijection, compute query answer
                    for mapping in bijections:
                        pred = compute_query(p, mapping, rev_ops, rev_res, drop_lz, op_semantics)
                        if pred == gold:
                            key = (rev_ops, rev_res, drop_lz, tuple(op_semantics.items()))
                            entry = hits_by_rule.setdefault(key, {
                                "rev_ops": rev_ops, "rev_res": rev_res, "drop_lz": drop_lz,
                                "op_semantics": list(op_semantics.items()),
                                "n_gold_bijections": 0,
                                "example_mapping": None,
                            })
                            entry["n_gold_bijections"] += 1
                            if entry["example_mapping"] is None:
                                entry["example_mapping"] = mapping
                if time.monotonic() - t0 > time_budget_s:
                    break
            if time.monotonic() - t0 > time_budget_s:
                break
        if time.monotonic() - t0 > time_budget_s:
            break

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
        "n_gold_rules": len(hits_by_rule),
        "n_gold_bijections": sum(h["n_gold_bijections"] for h in hits_by_rule.values()),
        "elapsed_s": time.monotonic() - t0,
        "hits": list(hits_by_rule.values()),
    }


# ---------------------- main ----------------------

def main():
    splits = json.load(open("cryptarithm_guess_plan/data/splits/guess_splits.json"))
    all_ids = splits["guess_train"] + splits["guess_val"] + splits["guess_test"]
    df = pd.read_csv("dataset/train.csv").set_index("id")

    n_total = len(all_ids)
    results = []
    n_gold_found = 0
    n_consistent = 0
    t_total = time.monotonic()
    for i, pid in enumerate(all_ids):
        prompt = df.loc[pid, "prompt"]
        gold = df.loc[pid, "answer"]
        r = investigate_puzzle(pid, prompt, gold, time_budget_s=60.0)
        results.append(r)
        if r.get("n_gold_bijections", 0) > 0:
            n_gold_found += 1
        if r.get("rules_with_bijection", 0) > 0:
            n_consistent += 1
        print(
            f"[{i+1:3}/{n_total}] {r['id']} syms={r.get('n_syms','?')} "
            f"rules={r.get('rules_tested','?')} biject={r.get('bijections_total',0):>4} "
            f"gold={r.get('n_gold_bijections',0)}/{r.get('n_gold_rules',0)} "
            f"{r.get('elapsed_s', 0):.1f}s"
        )

    print()
    print(f"Final: gold-matching: {n_gold_found}/{n_total}, "
          f"any-rule-fits: {n_consistent}/{n_total}")

    out_path = "cryptarithm_guess_plan/data/investigation_v3.jsonl"
    with open(out_path, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
