"""Z3-based investigation: for each puzzle and each rule, ask Z3 if there's
a bijection that fits ALL examples AND yields the gold answer for the query.

This is the strongest hypothesis test: if Z3 says SAT, the rule explains the
puzzle. If UNSAT for every rule, the puzzle uses something we haven't modeled.
"""
from __future__ import annotations
import sys
import json
import time
from pathlib import Path
from typing import Optional, Callable
from itertools import product
from dataclasses import dataclass

import pandas as pd
import z3

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cryptag.parse import parse_puzzle, ParsedPuzzle  # noqa: E402


# Rule grammar
# - rev_operands: reverse digits of each operand before applying op
# - rev_result: reverse digits of numeric result
# - drop_leading_zero: strip leading zeros from result string
# - op_semantics: per-op semantic
# - non_bijective: allow multiple symbols to share a digit

OP_NAMES = ("+", "-", "*", "/", "%", "|", "&", "^", "<", ">")

# Encoding decisions: we don't enumerate every operator semantic; we try the
# most-common ones from huikang's investigations:
#   + = add
#   - ∈ {sub, abs_diff}
#   * = mul
#   / = floordiv
#   % = mod
#   | ∈ {concat, reverse_concat, int_or}
#   & = int_and (rarely used)
#   ^ = int_xor (rarely used)
#   < ∈ {min, lt, max}
#   > ∈ {max, gt, min}

OP_VARIANTS = {
    "+": ["add"],
    "-": ["sub", "abs_diff"],
    "*": ["mul"],
    "/": ["floordiv"],
    "%": ["mod"],
    "|": ["concat", "reverse_concat", "int_or"],
    "&": ["int_and"],
    "^": ["int_xor"],
    "<": ["min", "lt", "max", "concat"],
    ">": ["max", "gt", "min", "reverse_concat"],
}


def reverse_int(n: int) -> int:
    s = str(n)
    sign = -1 if s.startswith("-") else 1
    return sign * int(str(abs(n))[::-1])


def encode_int(syms: list[str], mapping: dict[str, int]) -> int:
    try:
        return int("".join(str(mapping[s]) for s in syms))
    except KeyError:
        return -1


def apply_op(a: int, b: int, op: str, sem: str) -> Optional[int]:
    if sem == "add": return a + b
    if sem == "sub": return a - b
    if sem == "abs_diff": return abs(a - b)
    if sem == "mul": return a * b
    if sem == "floordiv": return None if b == 0 else a // b
    if sem == "mod": return None if b == 0 else a % b
    if sem == "concat": return int(f"{a}{b}")
    if sem == "reverse_concat": return int(f"{b}{a}")
    if sem == "int_or": return a | b
    if sem == "int_and": return a & b
    if sem == "int_xor": return a ^ b
    if sem == "lt": return 1 if a < b else 0
    if sem == "gt": return 1 if a > b else 0
    if sem == "min": return min(a, b)
    if sem == "max": return max(a, b)
    return None


def encode_result_to_symbols(result: int, mapping: dict[str, int],
                             drop_lz: bool, rev_res: bool) -> Optional[str]:
    if result is None or result < 0:
        return None
    if rev_res:
        result = reverse_int(result)
        if result < 0:
            return None
    s = str(result)
    if drop_lz:
        s = s.lstrip("0") or "0"
    inv = {v: k for k, v in mapping.items()}
    try:
        return "".join(inv[int(d)] for d in s)
    except KeyError:
        return None


# ------------------------ Z3 bijection enumeration ------------------------

def find_all_bijections_z3(
    p: ParsedPuzzle, all_syms: list[str],
    rev_ops: bool, rev_res: bool, drop_lz: bool,
    op_semantics: dict[str, str], distinct: bool = True,
    max_models: int = 50, timeout_ms: int = 5000
) -> list[dict[str, int]]:
    """Find up to max_models distinct bijections satisfying all examples under rule.

    Approach: Z3 with one Int per symbol, constrained to [0, 9].
    If distinct=True, enforce bijection.
    Encode each example as a fixed-arithmetic constraint.
    """
    s = z3.Solver()
    s.set("timeout", timeout_ms)
    z3_syms = {sym: z3.Int(f"d_{i}") for i, sym in enumerate(all_syms)}
    for v in z3_syms.values():
        s.add(v >= 0, v <= 9)
    if distinct:
        s.add(z3.Distinct(*z3_syms.values()))

    # For each example: encode (a, b, result) under the rule
    for eq in p.examples:
        if len(eq.operands_sym) != 2:
            return []
        a_syms = list(eq.operands_sym[0])
        b_syms = list(eq.operands_sym[1])
        rhs_syms = list(eq.rhs_sym)
        op = eq.operator
        if op not in op_semantics:
            return []
        sem = op_semantics[op]

        # Build Z3 integer values for operands
        # MSB-first
        def _val(syms_list, rev):
            if rev:
                syms_list = list(reversed(syms_list))
            total = z3.IntVal(0)
            for s_ in syms_list:
                total = total * 10 + z3_syms[s_]
            return total

        a_val = _val(a_syms, rev_ops)
        b_val = _val(b_syms, rev_ops)

        # Compute under op_sem
        if sem == "add":
            r_val = a_val + b_val
        elif sem == "sub":
            r_val = a_val - b_val
        elif sem == "abs_diff":
            d = a_val - b_val
            r_val = z3.If(d >= 0, d, -d)
        elif sem == "mul":
            r_val = a_val * b_val
        elif sem == "floordiv":
            # Z3 / on Int is truncated towards 0 (or undefined when 0; depends on encoding)
            r_val = z3.If(b_val == 0, z3.IntVal(-1), a_val / b_val)
        elif sem == "mod":
            r_val = z3.If(b_val == 0, z3.IntVal(-1), a_val % b_val)
        elif sem == "concat":
            # a * 10^len(b) + b
            r_val = a_val * (10 ** len(b_syms)) + b_val
        elif sem == "reverse_concat":
            r_val = b_val * (10 ** len(a_syms)) + a_val
        elif sem == "int_or" or sem == "int_and" or sem == "int_xor":
            # Bitwise ops would need BitVec — skip (rare in dataset)
            return []
        elif sem == "lt":
            r_val = z3.If(a_val < b_val, 1, 0)
        elif sem == "gt":
            r_val = z3.If(a_val > b_val, 1, 0)
        elif sem == "min":
            r_val = z3.If(a_val <= b_val, a_val, b_val)
        elif sem == "max":
            r_val = z3.If(a_val >= b_val, a_val, b_val)
        else:
            return []

        # Encode RHS value: rhs_syms (MSB-first, then possibly reversed for rev_res)
        # If drop_lz, the RHS can be shorter than the result digits
        rhs_len = len(rhs_syms)

        # Build candidate constraints: r_val (possibly reversed) when written
        # in base 10 with [optional leading zeros if !drop_lz] matches rhs_syms.
        # This is complex; the simplest approach is to ENUMERATE digit counts.

        # Build a Z3 expression for "decode rhs_syms" — under bijection it's just
        # the MSB-first encoding of rhs_syms. If rev_res is True, the actual
        # numeric result has its digits reversed; equivalently, "reverse of
        # decoded rhs". So:
        #   if rev_res=False: r_val == decode(rhs_syms) [exactly rhs_len digits if !drop_lz; or any digits if drop_lz]
        #   if rev_res=True: reverse(r_val) == decode(rhs_syms)
        # Encoding "reverse(r_val)" in Z3 is hard. We branch on the digit-count
        # of r_val instead and encode reversed-digit-by-digit alignment.

        # For simplicity: only handle drop_lz=False, len(rhs_syms) <= 6 cases via
        # digit-by-digit encoding.

        # MSB-first decode of rhs_syms
        rhs_decoded = z3.IntVal(0)
        for sy in rhs_syms:
            rhs_decoded = rhs_decoded * 10 + z3_syms[sy]

        if rev_res:
            # Reverse rhs digits = r_val (the actual computed value)
            # i.e., rhs encoded with digits REVERSED (LSB first) should equal r_val
            rhs_rev_decoded = z3.IntVal(0)
            for sy in reversed(rhs_syms):
                rhs_rev_decoded = rhs_rev_decoded * 10 + z3_syms[sy]
            # We need r_val == rhs_rev_decoded (and r_val has exactly rhs_len digits in base 10)
            if drop_lz:
                # r_val could be shorter; we constrain that r_val == rhs_rev_decoded
                # because dropping leading zeros from rhs would make this not match the original
                # We allow r_val to equal rhs_rev_decoded; the actual digit count is implicit.
                # Note: drop_lz applies to the WRITTEN form, so if rhs_rev_decoded has fewer
                # digits than rhs_len, it means rhs has leading zeros... but bijection rules out
                # leading zeros in symbol encoding? Actually no — encoding is just symbol-to-digit
                # via the mapping. Leading "zeros" of the bijected digit are fine.
                # Simplest: enforce r_val == rhs_rev_decoded.
                s.add(r_val == rhs_rev_decoded)
            else:
                s.add(r_val == rhs_rev_decoded)
        else:
            if drop_lz:
                s.add(r_val == rhs_decoded)
            else:
                # Enforce exact-length encoding: r_val has exactly rhs_len digits in base 10
                # I.e., 10^(rhs_len-1) <= r_val < 10^rhs_len, OR rhs_len == 1 and r_val == 0
                s.add(r_val == rhs_decoded)
                if rhs_len > 1:
                    s.add(r_val >= 10 ** (rhs_len - 1))

    # Enumerate models
    models = []
    while len(models) < max_models:
        chk = s.check()
        if chk != z3.sat:
            break
        m = s.model()
        mapping = {sym: m[z3_syms[sym]].as_long() for sym in all_syms}
        models.append(mapping)
        # Block this model and try again
        s.add(z3.Or(*[z3_syms[sym] != mapping[sym] for sym in all_syms]))
    return models


# ------------------------ per-puzzle test ------------------------

def collect_symbols(p: ParsedPuzzle) -> set[str]:
    s = set()
    for eq in p.examples:
        for chunk in eq.operands_sym:
            s |= set(chunk)
        s |= set(eq.rhs_sym)
    for chunk in p.query.operands_sym:
        s |= set(chunk)
    return s


@dataclass
class RuleSpec:
    rev_ops: bool
    rev_res: bool
    drop_lz: bool
    op_semantics: tuple  # tuple of (op, sem) pairs


def iter_rules(p: ParsedPuzzle):
    ops_in_p = set()
    for eq in p.examples:
        ops_in_p.add(eq.operator)
    if p.query.operator is not None:
        ops_in_p.add(p.query.operator)
    ops_in_p = sorted(ops_in_p)

    per_op_variants = [(op, OP_VARIANTS.get(op, [])) for op in ops_in_p]
    if any(not v for _, v in per_op_variants):
        return

    for rev_ops in (False, True):
        for rev_res in (False, True):
            for drop_lz in (False,):  # drop_lz adds combinatorics; defer
                for choice in product(*[v for _, v in per_op_variants]):
                    semantics = tuple(zip([op for op, _ in per_op_variants], choice))
                    yield RuleSpec(rev_ops, rev_res, drop_lz, semantics)


def test_puzzle(pid: str, prompt: str, gold: str, time_budget_s: float = 60.0):
    """Find rule + bijection that explain examples AND give gold for query."""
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

    hits_by_rule = {}
    total_rules_tried = 0
    total_bijections_seen = 0

    for rule in iter_rules(p):
        if time.monotonic() - t0 > time_budget_s:
            break
        total_rules_tried += 1
        op_sem_map = dict(rule.op_semantics)
        bijections = find_all_bijections_z3(
            p, syms, rule.rev_ops, rule.rev_res, rule.drop_lz,
            op_sem_map, distinct=True, max_models=20, timeout_ms=3000,
        )
        if not bijections:
            continue
        total_bijections_seen += len(bijections)
        # For each, compute query answer
        for mapping in bijections:
            qop = p.query.operator
            q_sem = op_sem_map[qop]
            try:
                a = int("".join(str(mapping[s]) for s in p.query.operands_sym[0]))
                b = int("".join(str(mapping[s]) for s in p.query.operands_sym[1]))
            except (KeyError, ValueError):
                continue
            if rule.rev_ops:
                a = int(str(a)[::-1])
                b = int(str(b)[::-1])
            r = apply_op(a, b, qop, q_sem)
            if r is None:
                continue
            encoded = encode_result_to_symbols(r, mapping, rule.drop_lz, rule.rev_res)
            if encoded is None:
                continue
            if encoded == gold:
                key = (rule.rev_ops, rule.rev_res, rule.drop_lz, rule.op_semantics)
                hits_by_rule.setdefault(key, []).append(mapping)

    return {
        "id": pid,
        "gold": gold,
        "n_syms": n_syms,
        "rules_tried": total_rules_tried,
        "bijections_seen": total_bijections_seen,
        "elapsed_s": time.monotonic() - t0,
        "hits": [
            {
                "rev_ops": k[0], "rev_res": k[1], "drop_lz": k[2],
                "op_semantics": list(k[3]),
                "n_bijections": len(v),
                "example_mapping": v[0],
            }
            for k, v in hits_by_rule.items()
        ],
    }


def main():
    splits = json.load(open("cryptarithm_guess_plan/data/splits/guess_splits.json"))
    all_ids = splits["guess_train"] + splits["guess_val"] + splits["guess_test"]
    df = pd.read_csv("dataset/train.csv").set_index("id")

    n_total = len(all_ids)
    results = []
    n_gold_found = 0
    t_total = time.monotonic()
    for i, pid in enumerate(all_ids):
        prompt = df.loc[pid, "prompt"]
        gold = df.loc[pid, "answer"]
        r = test_puzzle(pid, prompt, gold, time_budget_s=30.0)
        results.append(r)
        if r.get("hits"):
            n_gold_found += 1
        if (i + 1) % 10 == 0:
            print(f"[{i+1}/{n_total}] gold_found_so_far={n_gold_found} ({time.monotonic()-t_total:.1f}s)")
        if i < 30:
            print(f"  {pid}: {r.get('elapsed_s', 0):.1f}s, rules={r.get('rules_tried',0)}, "
                  f"bijections={r.get('bijections_seen',0)}, hits={len(r.get('hits',[]))}")

    print()
    print(f"Total puzzles where Z3 found a rule+bijection matching gold: {n_gold_found}/{n_total}")

    out_path = "cryptarithm_guess_plan/data/z3_investigation.jsonl"
    with open(out_path, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
