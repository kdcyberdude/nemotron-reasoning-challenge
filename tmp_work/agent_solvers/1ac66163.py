"""Solver for cryptarithm_deduce problem 1ac66163.

Rule inference (per problem) from the 5 training examples:

  Input format:  L0 L1 OP R0 R1   (length 5, OP is the operator at pos 2)
  Output:        encoded result (variable length)

  Three operators occur:
    '*'  → pure concatenation: result = RV chars + LV chars (no arithmetic)
    '+'  → reversed-digit ADD
    '-'  → reversed-digit SUB
  Reversed-digit means:  read each operand right-to-left, write the result
  right-to-left.  e.g. LV='aB' is read as bij[B]*10 + bij[a].

  The bijection (cipher char → digit 0-9) is searched over partial
  permutations that satisfy every arithmetic example; the '*' example is
  pure concat and does not constrain digits.
"""
from __future__ import annotations

from itertools import permutations


def _arith_ops_in(examples):
    ops = set()
    for ex in examples:
        inp = str(ex["input_value"])
        if len(inp) >= 3:
            ops.add(inp[2])
    return ops


def _detect_concat_dirs(examples):
    """For each op, decide whether output is concat(LV+RV) or concat(RV+LV).

    Returns a dict op_char -> 'fwd' (LV+RV) | 'rev' (RV+LV) | None.
    """
    by_op: dict[str, list[tuple[str, str, str]]] = {}
    for ex in examples:
        inp = str(ex["input_value"])
        out = str(ex["output_value"])
        if len(inp) != 5:
            continue
        lv, op, rv = inp[:2], inp[2], inp[3:5]
        by_op.setdefault(op, []).append((lv, rv, out))

    concat_dirs: dict[str, str] = {}
    for op, triples in by_op.items():
        fwd_all = all(o == lv + rv for lv, rv, o in triples)
        rev_all = all(o == rv + lv for lv, rv, o in triples)
        # Require at least one non-degenerate example (lv != rv) to distinguish
        # fwd from rev; otherwise pick rev (more common in this dataset).
        if fwd_all and not any(lv != rv and o == rv + lv for lv, rv, o in triples):
            concat_dirs[op] = "fwd"
        elif rev_all:
            concat_dirs[op] = "rev"
        elif fwd_all:
            concat_dirs[op] = "fwd"
    return concat_dirs


def _to_num_rev(s: str, bij: dict) -> int:
    """Read s with digits in REVERSE order (s[-1] is high digit, s[0] is low)."""
    n = 0
    for c in reversed(s):
        n = n * 10 + bij[c]
    return n


def _encode_rev(value: int, inv: dict) -> str | None:
    """Encode a non-negative int back as char string with reversed digit order."""
    if value < 0:
        return None
    digits = str(value)
    digits_rev = digits[::-1]
    try:
        return "".join(inv[int(d)] for d in digits_rev)
    except KeyError:
        return None


def _find_bijection(examples, concat_dirs):
    """Search for a bijection satisfying every arithmetic example.

    Only '+' (add) and '-' (sub) are treated as arithmetic here, with both
    operands read in reversed digit order and the result written in reversed
    digit order.  Concatenation operators are skipped (they do not constrain
    the bijection).
    """
    arith_chars: set[str] = set()
    arith_examples: list[tuple[str, str, str, str]] = []
    for ex in examples:
        inp = str(ex["input_value"])
        out = str(ex["output_value"])
        if len(inp) != 5:
            continue
        lv, op, rv = inp[:2], inp[2], inp[3:5]
        if op in concat_dirs:
            continue
        if op not in {"+", "-"}:
            continue
        arith_chars |= set(lv) | set(rv) | set(out)
        arith_examples.append((lv, op, rv, out))

    if not arith_examples:
        return None

    chars_sorted = sorted(arith_chars)
    if len(chars_sorted) > 10:
        return None

    for perm in permutations(range(10), len(chars_sorted)):
        bij = dict(zip(chars_sorted, perm))
        ok = True
        for lv, op, rv, out in arith_examples:
            a = _to_num_rev(lv, bij)
            b = _to_num_rev(rv, bij)
            if op == "+":
                res = a + b
            else:  # '-'
                res = a - b
            if res < 0:
                ok = False
                break
            # Encode result reversed and compare
            target = _to_num_rev(out, bij)
            if res != target:
                ok = False
                break
            # Result string length must equal len(str(res)) — no leading zeros
            if len(str(res)) != len(out):
                ok = False
                break
        if ok:
            return bij
    return None


def solve(question: str, examples: list) -> str:
    if len(question) != 5:
        return ""

    concat_dirs = _detect_concat_dirs(examples)
    q_lv, q_op, q_rv = question[:2], question[2], question[3:5]

    # If q_op is a concatenation operator, apply that rule directly.
    if q_op in concat_dirs:
        return (q_lv + q_rv) if concat_dirs[q_op] == "fwd" else (q_rv + q_lv)

    bij = _find_bijection(examples, concat_dirs)
    if bij is None:
        return ""

    # Some question chars may not have been pinned by training examples;
    # fall back to extending the bijection over the remaining digits.
    inv = {v: k for k, v in bij.items()}

    a = _to_num_rev(q_lv, bij) if all(c in bij for c in q_lv) else None
    b = _to_num_rev(q_rv, bij) if all(c in bij for c in q_rv) else None
    if a is None or b is None:
        return ""

    if q_op == "+":
        res = a + b
    elif q_op == "-":
        res = a - b
    else:
        return ""

    encoded = _encode_rev(res, inv)
    if encoded is None:
        return ""
    return encoded
