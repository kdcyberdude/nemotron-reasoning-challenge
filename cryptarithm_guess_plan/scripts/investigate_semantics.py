"""Systematic investigation of cryptarithm_guess puzzle semantics.

Combines:
  1. Z3 to enumerate digit-symbol bijections (or non-bijective maps) that
     satisfy ALL examples under a given rule.
  2. Brute force over RULE GRAMMAR: per-operator semantics × transforms
     (rev_operands, rev_result, drop_lz, leading-zero policy).
  3. For each bijection × rule, predicts the query answer and counts gold matches.

The rule grammar is informed by huikang's reasoners/equation_numeric.py which
enumerates a large set of candidate operations including off-by-one variants,
digit-wise operations, cross multiplies, and the formatting transforms
(prefix/suffix operator char marker, rev_ops, rev_res).
"""
from __future__ import annotations
import sys
import json
import time
from pathlib import Path
from itertools import permutations, product
from dataclasses import dataclass, field
from typing import Optional, Callable, Iterator

import pandas as pd
import z3

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cryptag.parse import parse_puzzle, ParsedPuzzle  # noqa: E402


# ---------------------- operator semantics catalog ----------------------

def _absdiff(a, b): return abs(a - b)
def _add(a, b): return a + b
def _sub(a, b): return a - b
def _mul(a, b): return a * b
def _floordiv(a, b): return None if b == 0 else a // b
def _mod(a, b): return None if b == 0 else a % b
def _concat(a, b): return int(f"{a}{b}")
def _reverse_concat(a, b): return int(f"{b}{a}")
def _int_or(a, b): return a | b
def _int_and(a, b): return a & b
def _int_xor(a, b): return a ^ b


def _digit_op(fn):
    def op(a, b):
        sa, sb = str(a), str(b)
        w = max(len(sa), len(sb))
        sa, sb = sa.zfill(w), sb.zfill(w)
        digits = [str(fn(int(x), int(y)) % 10) for x, y in zip(sa, sb)]
        return int("".join(digits))
    return op


_digit_or = _digit_op(lambda x, y: x | y)
_digit_and = _digit_op(lambda x, y: x & y)
_digit_xor = _digit_op(lambda x, y: x ^ y)
_digit_add = _digit_op(lambda x, y: x + y)
_digit_sub = _digit_op(lambda x, y: x - y)


# Catalog of named operators. Maps name → callable.
OPERATORS = {
    # Basic arithmetic
    "add": _add,
    "sub": _sub,
    "abs_diff": _absdiff,
    "rev_sub": lambda a, b: b - a,  # b - a
    "mul": _mul,
    "floordiv": _floordiv,
    "mod": _mod,

    # Off-by-one variants (huikang's rare set)
    "add+1": lambda a, b: a + b + 1,
    "add-1": lambda a, b: a + b - 1,
    "sub+1": lambda a, b: a - b + 1,
    "sub-1": lambda a, b: a - b - 1,
    "mul+1": lambda a, b: a * b + 1,
    "mul-1": lambda a, b: a * b - 1,

    # Concatenation
    "concat": _concat,
    "reverse_concat": _reverse_concat,

    # Min/max/compare
    "min": min,
    "max": max,
    "lt": lambda a, b: 1 if a < b else 0,
    "gt": lambda a, b: 1 if a > b else 0,

    # Bitwise
    "int_or": _int_or,
    "int_and": _int_and,
    "int_xor": _int_xor,

    # Digit-wise
    "digit_or": _digit_or,
    "digit_and": _digit_and,
    "digit_xor": _digit_xor,
    "digit_add": _digit_add,
    "digit_sub": _digit_sub,
}


# Per-operator-char candidates: rank by what huikang's investigations suggest.
# Order matters: tested first wins.
OP_VARIANTS_BASE = {
    "+": ["add", "concat", "reverse_concat", "abs_diff", "sub", "rev_sub", "mul",
          "add+1", "add-1", "min", "max"],
    "-": ["abs_diff", "sub", "rev_sub", "add", "min", "max",
          "sub-1", "sub+1"],
    "*": ["mul", "add", "concat", "reverse_concat", "abs_diff",
          "mul+1", "mul-1"],
    "/": ["floordiv", "mod", "sub", "abs_diff"],
    "%": ["mod", "floordiv", "sub", "abs_diff"],
    "|": ["concat", "reverse_concat", "int_or", "digit_or", "max", "add",
          "abs_diff"],
    "&": ["int_and", "digit_and", "min", "sub", "abs_diff", "mul"],
    "^": ["int_xor", "digit_xor", "add", "abs_diff", "sub", "mul"],
    "<": ["min", "lt", "max", "concat", "reverse_concat",
          "abs_diff", "sub", "add"],
    ">": ["max", "gt", "min", "reverse_concat", "concat",
          "abs_diff", "sub", "add"],
}


# ---------------------- transforms ----------------------

def reverse_int(n: int) -> int:
    s = str(n)
    sign = -1 if s.startswith("-") else 1
    return sign * int(str(abs(n))[::-1])


@dataclass(frozen=True)
class RuleSpec:
    rev_ops: bool
    rev_res: bool
    drop_lz: bool   # if True, leading zeros of result are stripped before encoding
    op_semantics: tuple  # tuple of (op_char, semantic_name) pairs


def apply_rule(a: int, b: int, op_char: str, rule: RuleSpec) -> Optional[int]:
    """Compute the numeric result under the rule."""
    if rule.rev_ops:
        a = reverse_int(a)
        b = reverse_int(b)
    op_dict = dict(rule.op_semantics)
    if op_char not in op_dict:
        return None
    fn = OPERATORS.get(op_dict[op_char])
    if fn is None:
        return None
    try:
        r = fn(a, b)
    except Exception:
        return None
    if r is None:
        return None
    if rule.rev_res:
        r = reverse_int(r)
    return r


def encode_result(result: int, mapping: dict[str, int], drop_lz: bool) -> Optional[str]:
    """Encode int result back to symbol string."""
    if result is None or result < 0:
        return None
    s = str(result)
    if drop_lz:
        s = s.lstrip("0") or "0"
    inv = {}
    for k, v in mapping.items():
        # Multiple symbols can map to same digit (non-bijective).
        # Pick the LAST one encountered. (Caller should prefer bijective.)
        inv[v] = k
    try:
        return "".join(inv[int(d)] for d in s)
    except KeyError:
        return None


def verify_example(eq, mapping: dict[str, int], rule: RuleSpec) -> bool:
    if len(eq.operands_sym) != 2:
        return False
    try:
        a = int("".join(str(mapping[s]) for s in eq.operands_sym[0]))
        b = int("".join(str(mapping[s]) for s in eq.operands_sym[1]))
    except (KeyError, ValueError):
        return False
    r = apply_rule(a, b, eq.operator, rule)
    if r is None:
        return False
    encoded = encode_result(r, mapping, rule.drop_lz)
    if encoded is None:
        return False
    return encoded == "".join(eq.rhs_sym)


# ---------------------- bijection enumeration ----------------------

def collect_symbols(p: ParsedPuzzle) -> set[str]:
    s = set()
    for eq in p.examples:
        for chunk in eq.operands_sym:
            s |= set(chunk)
        s |= set(eq.rhs_sym)
    for chunk in p.query.operands_sym:
        s |= set(chunk)
    return s


def enumerate_bijections(p: ParsedPuzzle, all_syms: list[str], rule: RuleSpec,
                          max_perms: int = 4_000_000) -> Iterator[dict[str, int]]:
    """Yield digit-symbol bijections that satisfy ALL examples under rule."""
    n = len(all_syms)
    if n > 10:
        return
    perm_count = 1
    for k in range(10, 10 - n, -1):
        perm_count *= k
    if perm_count > max_perms:
        return
    for perm in permutations(range(10), n):
        mapping = dict(zip(all_syms, perm))
        if all(verify_example(eq, mapping, rule) for eq in p.examples):
            yield mapping


# ---------------------- main per-puzzle investigation ----------------------

@dataclass
class PuzzleHit:
    rule: RuleSpec
    mapping: dict[str, int]
    pred: str


def investigate_puzzle(pid: str, prompt: str, gold: str,
                       max_perms: int = 4_000_000,
                       time_budget_s: float = 30.0) -> dict:
    """For each rule, enumerate bijections; check which give gold for query."""
    t0 = time.monotonic()
    try:
        p = parse_puzzle(prompt)
    except Exception as e:
        return {"id": pid, "error": f"parse: {e}"}

    syms = sorted(collect_symbols(p))
    n_syms = len(syms)
    if n_syms > 10:
        return {"id": pid, "n_syms": n_syms, "skip_reason": "too_many_syms"}

    # If the query has no operator, skip
    if p.query.operator is None:
        return {"id": pid, "n_syms": n_syms, "skip_reason": "no_query_op"}

    # Gather all operator chars used (examples + query)
    ops_in_p = sorted({eq.operator for eq in p.examples} | {p.query.operator})

    # Build per-op variant list
    per_op_variants = [(op, OP_VARIANTS_BASE.get(op, [])) for op in ops_in_p]
    if any(not v for _, v in per_op_variants):
        return {"id": pid, "n_syms": n_syms, "skip_reason": "no_variants_for_op"}

    hits_by_rule: dict[tuple, list[PuzzleHit]] = {}
    consistent_rules = 0
    total_bijections = 0
    rules_explored = 0

    # Iterate transforms × per-op semantics
    for rev_ops in (False, True):
        for rev_res in (False, True):
            for drop_lz in (False, True):
                for choice in product(*[v for _, v in per_op_variants]):
                    if time.monotonic() - t0 > time_budget_s:
                        break
                    semantics = tuple(zip([op for op, _ in per_op_variants], choice))
                    rule = RuleSpec(rev_ops, rev_res, drop_lz, semantics)
                    rules_explored += 1
                    found_any = False
                    for mapping in enumerate_bijections(p, syms, rule, max_perms):
                        found_any = True
                        total_bijections += 1
                        # Compute query
                        try:
                            qa = int("".join(str(mapping[s]) for s in p.query.operands_sym[0]))
                            qb = int("".join(str(mapping[s]) for s in p.query.operands_sym[1]))
                        except (KeyError, ValueError):
                            continue
                        qr = apply_rule(qa, qb, p.query.operator, rule)
                        if qr is None:
                            continue
                        pred = encode_result(qr, mapping, drop_lz)
                        if pred is None:
                            continue
                        if pred == gold:
                            hits_by_rule.setdefault(
                                (rev_ops, rev_res, drop_lz, semantics), []
                            ).append(PuzzleHit(rule, mapping, pred))
                    if found_any:
                        consistent_rules += 1
                if time.monotonic() - t0 > time_budget_s:
                    break
            if time.monotonic() - t0 > time_budget_s:
                break
        if time.monotonic() - t0 > time_budget_s:
            break

    return {
        "id": pid,
        "gold": gold,
        "n_syms": n_syms,
        "n_examples": len(p.examples),
        "ops_in_puzzle": ops_in_p,
        "query_op": p.query.operator,
        "rules_explored": rules_explored,
        "consistent_rules": consistent_rules,
        "total_bijections": total_bijections,
        "n_gold_hits": sum(len(v) for v in hits_by_rule.values()),
        "n_rules_with_gold_hit": len(hits_by_rule),
        "elapsed_s": time.monotonic() - t0,
        "hits_summary": [
            {
                "rev_ops": key[0],
                "rev_res": key[1],
                "drop_lz": key[2],
                "op_semantics": list(key[3]),
                "n_bijections_giving_gold": len(hits),
                "example_mapping": hits[0].mapping if hits else None,
            }
            for key, hits in hits_by_rule.items()
        ],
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
        r = investigate_puzzle(pid, prompt, gold, time_budget_s=30.0)
        results.append(r)
        if r.get("n_gold_hits", 0) > 0:
            n_gold_found += 1
        if r.get("consistent_rules", 0) > 0:
            n_consistent += 1
        if (i + 1) % 10 == 0:
            elapsed_total = time.monotonic() - t_total
            print(f"[{i+1}/{n_total}] gold_hits={n_gold_found} consistent_rules={n_consistent} ({elapsed_total:.0f}s)")

    print()
    print(f"Summary:")
    print(f"  consistent rule found: {n_consistent}/{n_total}")
    print(f"  gold-matching rule+bijection found: {n_gold_found}/{n_total}")

    out_path = "cryptarithm_guess_plan/data/investigation_v2.jsonl"
    with open(out_path, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"  Saved to {out_path}")


if __name__ == "__main__":
    main()
