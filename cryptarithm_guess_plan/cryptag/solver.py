"""Cryptarithm guess solver — mixed-operator-aware Z3-backed solver.

Strategy:
  1. Parse puzzle into examples + query.
  2. Collect all digit-symbols across examples and query.
  3. Declare a Z3 Int per symbol; constrain each to 0..9; constrain bijection.
  4. For each example, encode the equation under that example's operator
     (Z3-native for + - * / %; bit-vector / digit-wise for | & ^ < >).
  5. Optionally try both with and without result-reverse transform.
  6. Solve; if unique, apply digit-map to query and compute under query's operator.
"""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from itertools import permutations, product
from typing import Optional, Callable
import z3

from .parse import parse_puzzle, ParsedPuzzle, OP_CHARS
from .op_semantics import OP_TABLE, AMBIGUOUS_CANDIDATES


# ------------------------ public types ------------------------

class Outcome(str, Enum):
    UNIQUE = "unique"
    AMBIGUOUS = "ambiguous"
    UNSOLVABLE = "unsolvable"
    PARSE_ERROR = "parse_error"


@dataclass
class SolveResult:
    outcome: Outcome
    answer: Optional[str]
    answer_int: Optional[int]
    digit_map: Optional[dict[str, int]]
    result_reverse: Optional[bool]
    candidate_count: int
    notes: str = ""


# ------------------------ helpers ------------------------

NATIVE_Z3_OPS = {"+", "-", "*", "/", "%"}


def _to_int(symbols: list[str], mapping: dict[str, int]) -> int:
    n = 0
    for s in symbols:
        n = n * 10 + mapping[s]
    return n


def _reverse_int(n: int) -> int:
    sign = -1 if n < 0 else 1
    return sign * int(str(abs(n))[::-1])


# ------------------------ unified Z3 encoder ------------------------

def _z3_value_for_operand(symbols: list[str], z3_syms: dict[str, z3.ArithRef]) -> z3.ArithRef:
    """Build a Z3 integer from a sequence of digit-symbols, MSB-first."""
    total: z3.ArithRef = z3.IntVal(0)
    for sym in symbols:
        total = total * 10 + z3_syms[sym]
    return total


def _z3_digitwise(a_syms: list[str], b_syms: list[str], rhs_syms: list[str],
                  z3_syms: dict[str, z3.ArithRef], per_digit: str) -> Optional[z3.BoolRef]:
    """Build a constraint for digit-wise op (|, &, ^).

    The widening pads MSB with zeros so that operand width = max(len(a), len(b)).
    Result must have length = widened width.
    """
    w = max(len(a_syms), len(b_syms))
    if len(rhs_syms) != w:
        return None  # digit-wise op preserves width — mismatch means unsat
    # Left-pad operands with implicit 0 digits
    pad = w - len(a_syms)
    a_d = [z3.IntVal(0)] * pad + [z3_syms[s] for s in a_syms]
    pad = w - len(b_syms)
    b_d = [z3.IntVal(0)] * pad + [z3_syms[s] for s in b_syms]
    r_d = [z3_syms[s] for s in rhs_syms]
    # For digit-wise on 0..9 (NOT 0..1), we precompute table via case-splits
    constraints = []
    for ad, bd, rd in zip(a_d, b_d, r_d):
        # Build constraint: per-digit op
        # We enumerate (x, y) in 0..9 × 0..9 → result % 10
        cases = []
        for x in range(10):
            for y in range(10):
                if per_digit == "|":
                    r = (x | y) % 10
                elif per_digit == "&":
                    r = (x & y) % 10
                elif per_digit == "^":
                    r = (x ^ y) % 10
                else:
                    return None
                cases.append(z3.And(ad == x, bd == y, rd == r))
        constraints.append(z3.Or(*cases))
    return z3.And(*constraints)


def _z3_compare(a_syms: list[str], b_syms: list[str], rhs_syms: list[str],
                z3_syms: dict[str, z3.ArithRef], op: str) -> Optional[z3.BoolRef]:
    """Compare ops < > → single-digit result 0/1."""
    a = _z3_value_for_operand(a_syms, z3_syms)
    b = _z3_value_for_operand(b_syms, z3_syms)
    if len(rhs_syms) != 1:
        return None
    r = z3_syms[rhs_syms[0]]
    if op == "<":
        return r == z3.If(a < b, 1, 0)
    if op == ">":
        return r == z3.If(a > b, 1, 0)
    return None


def _z3_equation_constraint(eq, z3_syms: dict[str, z3.ArithRef], reverse_result: bool) -> Optional[z3.BoolRef]:
    """Build Z3 constraint for one example equation, or None if can't encode."""
    if len(eq.operands_sym) != 2:
        return None
    a_syms = list(eq.operands_sym[0])
    b_syms = list(eq.operands_sym[1])
    rhs_syms = list(eq.rhs_sym)

    # Z3-native arithmetic ops
    if eq.operator in NATIVE_Z3_OPS:
        a = _z3_value_for_operand(a_syms, z3_syms)
        b = _z3_value_for_operand(b_syms, z3_syms)
        if eq.operator == "+":
            expr = a + b
        elif eq.operator == "-":
            expr = a - b
        elif eq.operator == "*":
            expr = a * b
        elif eq.operator == "/":
            # divide-by-zero sentinel = -1
            expr = z3.If(b == 0, z3.IntVal(-1), a / b)
        elif eq.operator == "%":
            expr = z3.If(b == 0, z3.IntVal(-1), a % b)
        else:
            return None
        rhs_val = _z3_value_for_operand(rhs_syms, z3_syms)
        if reverse_result:
            # Reverse can be encoded for fixed-width results: enumerate widths.
            # For each candidate width w (1..N), constrain rhs_val and reversed(expr)
            # to match. We do this by branching on the LENGTH of rhs (which is fixed)
            # and reversing the result digits to match.
            w = len(rhs_syms)
            # We build: reverse the rhs_val DIGITS (since width=w) — but operand=expr
            # is unknown width. So we constrain expr to have exactly w digits
            # AND expr's digits reversed == rhs_val's digits.
            # Build expr as sum of digit-vars d_0..d_{w-1} (MSB first)
            # The reversed-rhs equals expr.
            reversed_rhs = z3.IntVal(0)
            for i in range(w):
                # i-th digit MSB-first of rhs in symbols
                # Reversing means: rhs[w-1-i] is the i-th MSB digit
                # When we want expr's digits to equal reverse of rhs digits:
                # expr (read MSB-first) == reverse(rhs) (read MSB-first)
                #   = z3 expression of rhs_syms[w-1-i] as MSB-first
                reversed_rhs = reversed_rhs * 10 + z3_syms[rhs_syms[w - 1 - i]]
            return expr == reversed_rhs
        return expr == rhs_val

    if eq.operator in ("|", "&", "^"):
        if reverse_result:
            # Build per-digit op then reverse: same digits but mapped to reversed positions
            w = max(len(a_syms), len(b_syms))
            if len(rhs_syms) != w:
                return None
            pad = w - len(a_syms)
            a_d = [z3.IntVal(0)] * pad + [z3_syms[s] for s in a_syms]
            pad = w - len(b_syms)
            b_d = [z3.IntVal(0)] * pad + [z3_syms[s] for s in b_syms]
            # rhs reversed: rhs_syms[w-1-i] aligns with a_d[i] op b_d[i]
            constraints = []
            for i, (ad, bd) in enumerate(zip(a_d, b_d)):
                rd = z3_syms[rhs_syms[w - 1 - i]]
                cases = []
                for x in range(10):
                    for y in range(10):
                        if eq.operator == "|": r = (x | y) % 10
                        elif eq.operator == "&": r = (x & y) % 10
                        else: r = (x ^ y) % 10
                        cases.append(z3.And(ad == x, bd == y, rd == r))
                constraints.append(z3.Or(*cases))
            return z3.And(*constraints)
        return _z3_digitwise(a_syms, b_syms, rhs_syms, z3_syms, eq.operator)

    if eq.operator in ("<", ">"):
        if reverse_result:
            # Compare result is 1 digit; reversed = same digit
            return _z3_compare(a_syms, b_syms, rhs_syms, z3_syms, eq.operator)
        return _z3_compare(a_syms, b_syms, rhs_syms, z3_syms, eq.operator)

    return None


def _try_z3_solve(p: ParsedPuzzle, all_syms: list[str], reverse_result: bool,
                  distinct: bool = True) -> Optional[dict[str, int]]:
    """Try Z3 with optional bijection constraint. Returns mapping if unique, else None."""
    if not p.examples:
        return None
    s = z3.Solver()
    s.set("timeout", 10_000)  # 10s per call
    z3_syms: dict[str, z3.ArithRef] = {sym: z3.Int(f"d_{i}") for i, sym in enumerate(all_syms)}
    for v in z3_syms.values():
        s.add(v >= 0, v <= 9)
    if distinct:
        s.add(z3.Distinct(*z3_syms.values()))

    for eq in p.examples:
        c = _z3_equation_constraint(eq, z3_syms, reverse_result)
        if c is None:
            return None
        s.add(c)

    chk = s.check()
    if chk != z3.sat:
        return None
    m = s.model()
    first = {sym: m[z3_syms[sym]].as_long() for sym in all_syms}

    # Uniqueness check
    s.add(z3.Or(*[z3_syms[sym] != first[sym] for sym in all_syms]))
    chk2 = s.check()
    if chk2 == z3.sat:
        return None  # ambiguous
    if chk2 == z3.unknown:
        # Timeout on uniqueness — accept first solution heuristically
        return first
    return first


# ------------------------ verification ------------------------

def _verify_example(eq, mapping: dict[str, int], reverse_result: bool,
                    op_overrides: Optional[dict[str, Callable]] = None) -> bool:
    if len(eq.operands_sym) != 2:
        return False
    a = _to_int(list(eq.operands_sym[0]), mapping)
    b = _to_int(list(eq.operands_sym[1]), mapping)
    op_fn = (op_overrides or {}).get(eq.operator) or OP_TABLE.get(eq.operator)
    if op_fn is None:
        return False
    try:
        result = op_fn(a, b)
    except Exception:
        return False
    if result is None:
        return False
    if reverse_result:
        result = _reverse_int(result)
    rhs_val = _to_int(list(eq.rhs_sym), mapping)
    return result == rhs_val


def _verify_all_examples(p: ParsedPuzzle, mapping: dict[str, int], reverse_result: bool,
                         op_overrides: Optional[dict[str, Callable]] = None) -> bool:
    for eq in p.examples:
        if not _verify_example(eq, mapping, reverse_result, op_overrides):
            return False
    return True


# ------------------------ query answering ------------------------

def _compute_query_answer(p: ParsedPuzzle, mapping: dict[str, int], reverse_result: bool,
                          query_op: Optional[str] = None,
                          op_overrides: Optional[dict[str, Callable]] = None) -> tuple[Optional[str], Optional[int]]:
    """Compute (answer_str, answer_int)."""
    if len(p.query.operands_sym) != 2:
        return None, None
    op = query_op or p.query.operator
    if op is None:
        return None, None
    a = _to_int(list(p.query.operands_sym[0]), mapping)
    b = _to_int(list(p.query.operands_sym[1]), mapping)
    op_fn = (op_overrides or {}).get(op) or OP_TABLE.get(op)
    if op_fn is None:
        return None, None
    try:
        result = op_fn(a, b)
    except Exception:
        return None, None
    if result is None:
        return None, None
    if reverse_result:
        result = _reverse_int(result)
    if result < 0:
        return None, result
    inv = {v: k for k, v in mapping.items()}
    result_digits = list(str(result))
    try:
        ans_str = "".join(inv[int(d)] for d in result_digits)
    except KeyError:
        return None, result
    return ans_str, result


# ------------------------ main solve loop ------------------------

def _collect_symbols(p: ParsedPuzzle) -> set[str]:
    sym_set: set[str] = set()
    for eq in p.examples:
        for chunk in eq.operands_sym:
            sym_set |= set(chunk)
        sym_set |= set(eq.rhs_sym)
    for chunk in p.query.operands_sym:
        sym_set |= set(chunk)
    return sym_set


def _solve_with_examples(p: ParsedPuzzle, all_syms: list[str]) -> Optional[tuple[dict[str, int], bool]]:
    """Find a unique (mapping, reverse_result) consistent with examples.

    Tries both reverse_result=False and True via Z3. If neither yields a unique
    bijection, falls back to non-bijection Z3. Returns the (map, reverse) pair
    or None.
    """
    # Try canonical bijection first
    for reverse_result in (False, True):
        m = _try_z3_solve(p, all_syms, reverse_result, distinct=True)
        if m is not None:
            return (m, reverse_result)

    # Fallback: non-distinct (allows >10 symbol puzzles)
    if len(all_syms) > 10:
        for reverse_result in (False, True):
            m = _try_z3_solve(p, all_syms, reverse_result, distinct=False)
            if m is not None:
                return (m, reverse_result)
    return None


def solve(text: str) -> SolveResult:
    """Main entry: parse → solve bijection → answer query."""
    try:
        p = parse_puzzle(text)
    except Exception as e:
        return SolveResult(outcome=Outcome.PARSE_ERROR, answer=None, answer_int=None,
                           digit_map=None, result_reverse=None, candidate_count=0,
                           notes=str(e))

    sym_set = _collect_symbols(p)
    if not sym_set:
        return SolveResult(outcome=Outcome.PARSE_ERROR, answer=None, answer_int=None,
                           digit_map=None, result_reverse=None, candidate_count=0,
                           notes="no symbols")
    all_syms = sorted(sym_set)

    pair = _solve_with_examples(p, all_syms)
    if pair is None:
        return SolveResult(outcome=Outcome.UNSOLVABLE, answer=None, answer_int=None,
                           digit_map=None, result_reverse=None, candidate_count=0,
                           notes="no unique mapping consistent with examples")
    mapping, reverse_result = pair

    # Verify the mapping against examples in pure Python (sanity)
    if not _verify_all_examples(p, mapping, reverse_result):
        return SolveResult(outcome=Outcome.UNSOLVABLE, answer=None, answer_int=None,
                           digit_map=mapping, result_reverse=reverse_result, candidate_count=0,
                           notes="z3 returned a mapping that fails Python verification")

    # Phase 0 simplification: if query op is None, return UNSOLVABLE
    if p.query.operator is None:
        return SolveResult(outcome=Outcome.UNSOLVABLE, answer=None, answer_int=None,
                           digit_map=mapping, result_reverse=reverse_result, candidate_count=0,
                           notes="query operator is None (unsupported in Phase 0)")

    ans_str, ans_int = _compute_query_answer(p, mapping, reverse_result, query_op=p.query.operator)
    if ans_str is None:
        return SolveResult(outcome=Outcome.UNSOLVABLE, answer=None, answer_int=ans_int,
                           digit_map=mapping, result_reverse=reverse_result, candidate_count=0,
                           notes="mapping found but query answer back-translation failed")

    return SolveResult(outcome=Outcome.UNIQUE, answer=ans_str, answer_int=ans_int,
                       digit_map=mapping, result_reverse=reverse_result,
                       candidate_count=1, notes="")
