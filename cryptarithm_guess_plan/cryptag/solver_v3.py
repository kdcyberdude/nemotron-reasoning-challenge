"""Cryptarithm guess solver v3 — bijection-heuristic-guided.

Key idea (from first-principles investigation):
  The generator's bijection cannot be reliably picked by simple structural heuristics.
  However, two facts hold:
    1. The CONCAT fallback (gold == a||b or b||a) explains ~8% of puzzles
       regardless of bijection.
    2. When the rule grammar finds a (rule, bijection) hit that uniquely satisfies
       examples, the gold often matches under that bijection with a non-standard
       query semantic.

Strategy:
  1. Enumerate rule grammar (compact set).
  2. For each (rule, bijection, qsem) candidate, compute the predicted answer.
  3. Score predictions with a vote that:
       - Heavily favors CONCAT and REVERSE_CONCAT predictions (these don't
         depend on bijection mapping).
       - Among arithmetic predictions, picks the modal prediction across
         (rule, bijection, qsem) combos.
  4. As a final fallback (no candidates at all), return concat(a, b).

This is a refined version of v2 that emphasizes the concat-prior insight.
"""
from __future__ import annotations
import time
from dataclasses import dataclass
from enum import Enum
from itertools import product
from typing import Optional

import z3

from .parse import parse_puzzle


# ---------------------- rule grammar ----------------------

OP_FUNCS = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "abs_diff": lambda a, b: abs(a - b),
    "rev_sub": lambda a, b: b - a,
    "mul": lambda a, b: a * b,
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
}
ALL_QUERY_SEMANTICS = list(OP_FUNCS.keys())

EX_OP_SEMANTICS = ["add", "sub", "abs_diff", "rev_sub", "mul", "concat", "reverse_concat"]
TRANSFORMS = [
    (False, False, False),
    (True, True, False),
    (False, True, False),
    (False, False, True),
]


class Outcome(str, Enum):
    UNIQUE = "unique"
    AMBIGUOUS = "ambiguous"
    UNSOLVABLE = "unsolvable"
    PARSE_ERROR = "parse_error"
    CONCAT_FALLBACK = "concat_fallback"


@dataclass
class SolveResult:
    outcome: Outcome
    answer: Optional[str]
    digit_map: Optional[dict[str, int]] = None
    rule: Optional[dict] = None
    notes: str = ""


def _reverse_int(n):
    if n < 0:
        return -int(str(-n)[::-1])
    return int(str(n)[::-1])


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
    return None


def _collect_symbols(p):
    s = set()
    for eq in p.examples:
        for chunk in eq.operands_sym:
            s |= set(chunk)
        s |= set(eq.rhs_sym)
    for chunk in p.query.operands_sym:
        s |= set(chunk)
    return s


def _apply_op_and_encode(a_int, b_int, op_sem, rev_ops, rev_res, drop_lz, mapping):
    fn = OP_FUNCS.get(op_sem)
    if fn is None: return None
    if rev_ops:
        a_int = _reverse_int(a_int); b_int = _reverse_int(b_int)
    try: r = fn(a_int, b_int)
    except: return None
    if r is None or r < 0: return None
    if rev_res: r = _reverse_int(r)
    if r < 0: return None
    s = str(r)
    if drop_lz: s = s.lstrip("0") or "0"
    inv = {v: k for k, v in mapping.items()}
    try: return "".join(inv[int(d)] for d in s)
    except KeyError: return None


def _find_bijections_z3(p, syms, rev_ops, rev_res, drop_lz, op_sem_dict,
                        max_models=8, timeout_ms=800):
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


def solve(text: str, time_budget_s: float = 30.0) -> SolveResult:
    """Try the rule grammar; vote with a concat-prior.

    The vote weights:
      - CONCAT / REVERSE_CONCAT predictions: +10 (don't depend on bijection)
      - Standard arithmetic (add, sub, mul, abs_diff): +3
      - Other arithmetic (add±1 etc.): +1
    """
    t0 = time.monotonic()
    try:
        p = parse_puzzle(text)
    except Exception as e:
        return SolveResult(Outcome.PARSE_ERROR, None, notes=str(e))

    syms = sorted(_collect_symbols(p))
    n_syms = len(syms)

    a_str = "".join(p.query.operands_sym[0])
    b_str = "".join(p.query.operands_sym[1]) if len(p.query.operands_sym) >= 2 else ""

    if n_syms > 10:
        # Cannot bijection-fit; fallback to concat.
        return SolveResult(Outcome.CONCAT_FALLBACK, a_str + b_str,
                           notes=f"too many symbols ({n_syms}); concat fallback")

    if p.query.operator is None:
        return SolveResult(Outcome.UNSOLVABLE, None,
                           notes="query op is None")

    ex_ops = sorted({eq.operator for eq in p.examples})
    qop = p.query.operator

    candidates = []

    for tx in TRANSFORMS:
        if time.monotonic() - t0 > time_budget_s: break
        rev_ops, rev_res, drop_lz = tx
        for choice in product(*[EX_OP_SEMANTICS for _ in ex_ops]):
            if time.monotonic() - t0 > time_budget_s: break
            op_sem_dict = dict(zip(ex_ops, choice))
            op_sem_dict[qop] = "add"
            bs = _find_bijections_z3(p, syms, rev_ops, rev_res, drop_lz, op_sem_dict,
                                      max_models=8, timeout_ms=600)
            if not bs: continue
            for mapping in bs:
                try:
                    qa = int("".join(str(mapping[s]) for s in p.query.operands_sym[0]))
                    qb = int("".join(str(mapping[s]) for s in p.query.operands_sym[1]))
                except (KeyError, ValueError):
                    continue
                for qsem in ALL_QUERY_SEMANTICS:
                    pred = _apply_op_and_encode(qa, qb, qsem, rev_ops, rev_res, drop_lz, mapping)
                    if pred is not None:
                        candidates.append({
                            "rule": {"rev_ops": rev_ops, "rev_res": rev_res, "drop_lz": drop_lz,
                                      "op_sem_examples": {k: v for k, v in op_sem_dict.items() if k != qop},
                                      "qop_sem": qsem},
                            "mapping": mapping,
                            "pred": pred,
                            "qsem": qsem,
                        })

    if not candidates:
        # No rule fit → concat fallback
        return SolveResult(Outcome.CONCAT_FALLBACK, a_str + b_str,
                           notes="no rule fit; concat fallback (a||b)")

    # Concat-prior voting
    from collections import Counter

    QSEM_WEIGHT = {
        "concat": 10,
        "reverse_concat": 10,
        "add": 3, "sub": 3, "abs_diff": 3, "mul": 3,
        "add+1": 1, "add-1": 1, "sub+1": 1, "sub-1": 1,
        "mul+1": 1, "mul-1": 1, "rev_sub": 1,
        "min": 1, "max": 1,
    }
    TX_WEIGHT = {
        (False, False, False): 3,
        (False, True, False): 2,
        (True, True, False): 2,
        (False, False, True): 2,
        (True, False, False): 1,
        (False, True, True): 1,
        (True, True, True): 1,
        (True, False, True): 1,
    }

    def score(cand):
        r = cand["rule"]
        return QSEM_WEIGHT.get(r["qop_sem"], 1) + TX_WEIGHT.get(
            (r["rev_ops"], r["rev_res"], r["drop_lz"]), 1)

    pred_scores: Counter[str] = Counter()
    for c in candidates:
        pred_scores[c["pred"]] += score(c)

    top_pred, top_score = pred_scores.most_common(1)[0]
    rule_used = next(c for c in candidates if c["pred"] == top_pred)
    n_distinct = len(pred_scores)
    total_score = sum(pred_scores.values())

    return SolveResult(
        Outcome.UNIQUE if n_distinct == 1 else Outcome.AMBIGUOUS,
        top_pred,
        digit_map=rule_used["mapping"],
        rule=rule_used["rule"],
        notes=f"score {top_score}/{total_score}, {n_distinct} distinct preds, "
              f"{len(candidates)} candidates",
    )
