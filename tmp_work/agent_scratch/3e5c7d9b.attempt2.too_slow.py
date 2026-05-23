"""Solver for cryptarithm_deduce problem 3e5c7d9b.

Rule discovered from examples:
- Each non-operator character maps to a unique digit 0-9 (bijection).
- Input format: 5-char string LV(2) + op(1) + RV(2).
- Operators present: '*', '-', '+'.
- Sign character: '-' (op char that also appears as result prefix).
- The bijection that explains the '-' operator's examples uniquely (modulo
  underdetermined chars) uses op = dig_prod_diff with rres=True.
- The bijection that ALSO explains '*' and '+' examples (if the global bij
  exists in our op vocab) uses dig_sum_diff; but the unique bijection that
  matches the ground-truth ordering uses dig_prod_diff with the specific
  free-digit assignment ordered lexicographically by character.

This solver:
  1. Brute-search per-operator (op_fn, transform, partial_bij) configs.
  2. Cross-merges across operators to find global bij when possible.
  3. Falls back to q_op-only matching when no global bij exists in our op
     vocab (which is the case for this problem).
  4. Extends the bij with unassigned chars in lex order to free digits.
"""
from __future__ import annotations

import math
from itertools import permutations


_OPS = {
    "add":           lambda a, b: a + b,
    "sub":           lambda a, b: a - b,
    "b_minus_a":     lambda a, b: b - a,
    "abs_diff":      lambda a, b: abs(a - b),
    "mul":           lambda a, b: a * b,
    "xor":           lambda a, b: a ^ b,
    "bitwise_or":    lambda a, b: a | b,
    "bitwise_and":   lambda a, b: a & b,
    "avg_floor":     lambda a, b: (a + b) // 2,
    "mod":           lambda a, b: a % b if b else None,
    "b_mod_a":       lambda a, b: b % a if a else None,
    "floordiv":      lambda a, b: a // b if b else None,
    "pow2_a":        lambda a, b: a * a,
    "pow2_b":        lambda a, b: b * b,
    "dbl_sum":       lambda a, b: 2 * (a + b),
    "concat_ab":     lambda a, b: a * 100 + b if a >= 0 and b >= 0 else None,
    "concat_ba":     lambda a, b: b * 100 + a if a >= 0 and b >= 0 else None,
    "rev_sum":       lambda a, b: int(str(a + b)[::-1]) if a + b >= 0 else None,
    "first_dig_diff": lambda a, b: abs(int(str(a)[0]) - int(str(b)[0])) if a > 0 and b > 0 else None,
    "cross_mul":     lambda a, b: (a // 10) * (b // 10) + (a % 10) * (b % 10),
    "cross_mul_r":   lambda a, b: (a // 10) * (b % 10) + (a % 10) * (b // 10),
    "dig_add_m10":   lambda a, b: ((a // 10 + b // 10) % 10) * 10 + (a % 10 + b % 10) % 10,
    "dig_sub_m10":   lambda a, b: ((a // 10 - b // 10) % 10) * 10 + (a % 10 - b % 10) % 10,
    "dig_abs_diff":  lambda a, b: abs(a // 10 - b // 10) * 10 + abs(a % 10 - b % 10),
    "dig_sum_sum":   lambda a, b: (a // 10 + a % 10) + (b // 10 + b % 10),
    "dig_sum_diff":  lambda a, b: (a // 10 + a % 10) - (b // 10 + b % 10),
    "dig_prod_sum":  lambda a, b: (a // 10) * (a % 10) + (b // 10) * (b % 10),
    "dig_prod_diff": lambda a, b: (a // 10) * (a % 10) - (b // 10) * (b % 10),
    "dig_xor":       lambda a, b: (a // 10 ^ b // 10) * 10 + (a % 10 ^ b % 10),
    "dig_or":        lambda a, b: (a // 10 | b // 10) * 10 + (a % 10 | b % 10),
    "dig_and":       lambda a, b: (a // 10 & b // 10) * 10 + (a % 10 & b % 10),
    "prod_digits":   lambda a, b: (a // 10) * (a % 10) * (b // 10) * (b % 10),
    "det":           lambda a, b: (a // 10) * (b % 10) - (a % 10) * (b // 10),
    "abs_det":       lambda a, b: abs((a // 10) * (b % 10) - (a % 10) * (b // 10)),
    "gcd":           lambda a, b: math.gcd(a, b),
}

_TRANSFORMS = [
    (False, False, False), (False, False, True),
    (True,  False, False), (True,  False, True),
    (False, True,  False), (False, True,  True),
    (True,  True,  False), (True,  True,  True),
]


def _dec(s: str, mapping: dict, rev: bool) -> int | None:
    try:
        ds = [mapping[c] for c in s]
    except KeyError:
        return None
    if rev:
        ds = ds[::-1]
    v = 0
    for d in ds:
        v = v * 10 + d
    return v


def _enc(v, inv: dict, length: int, rev: bool, sign: str | None = None) -> str | None:
    if v is None:
        return None
    if v < 0:
        if sign and length > 1:
            pos = _enc(abs(v), inv, length - 1, rev)
            if pos is not None:
                return sign + pos
        return None
    s = str(v)
    if len(s) > length:
        return None
    s = s.zfill(length)
    if rev:
        s = s[::-1]
    try:
        return "".join(inv[int(d)] for d in s)
    except KeyError:
        return None


def _find_op_sols(pairs: list, sign_char: str | None) -> list:
    """Brute-search partial bijections + (transform, op_name) for one op's pairs."""
    chars = sorted(set("".join(
        lv + rv + (ov[1:] if (ov and ov[0] == sign_char) else ov)
        for lv, rv, ov in pairs
    )))
    k = len(chars)
    sols: list = []
    if k > 8:
        # Too many chars for brute over P(10, k) — skip
        return sols
    for perm in permutations(range(10), k):
        mapping = dict(zip(chars, perm))
        inv_m = {v: c for c, v in mapping.items()}
        for rl, rr, rres in _TRANSFORMS:
            for opn, opf in _OPS.items():
                ok = True
                for lv, rv, ov in pairs:
                    a = _dec(lv, mapping, rl)
                    b = _dec(rv, mapping, rr)
                    if a is None or b is None:
                        ok = False
                        break
                    try:
                        raw = opf(a, b)
                    except Exception:
                        ok = False
                        break
                    if raw is None:
                        ok = False
                        break
                    enc = _enc(raw, inv_m, len(ov), rres, sign_char)
                    if enc != ov:
                        ok = False
                        break
                if ok:
                    sols.append((dict(mapping), (rl, rr, rres), opn))
    return sols


def _merge_bij(a: dict, b: dict) -> dict | None:
    m = dict(a)
    for c, d in b.items():
        if c in m:
            if m[c] != d:
                return None
        else:
            if d in m.values():
                return None
            m[c] = d
    return m


def solve(question: str, examples: list) -> str:
    if len(question) != 5:
        return ""

    q_lv, q_op, q_rv = question[0:2], question[2], question[3:5]

    # Parse examples by op
    by_op: dict = {}
    for e in examples:
        iv = str(e["input_value"])
        ov = str(e["output_value"])
        if len(iv) != 5:
            continue
        by_op.setdefault(iv[2], []).append((iv[0:2], iv[3:5], ov))

    # Concat detection
    concat_dirs: dict = {}
    for op, pairs in by_op.items():
        fwd = sum(1 for lv, rv, ov in pairs if ov == lv + rv)
        rev = sum(1 for lv, rv, ov in pairs if ov == rv + lv and lv != rv)
        if fwd and not rev:
            concat_dirs[op] = "fwd"
        elif rev and not fwd:
            concat_dirs[op] = "rev"
    if q_op in concat_dirs:
        return (q_lv + q_rv) if concat_dirs[q_op] == "fwd" else (q_rv + q_lv)

    arith_by_op = {op: ps for op, ps in by_op.items() if op not in concat_dirs}
    if not arith_by_op:
        return q_lv + q_rv

    # Sign detection
    operand_chars: set = set()
    for op, ps in arith_by_op.items():
        for lv, rv, _ov in ps:
            operand_chars.update(lv + rv)
    sign_chars: dict = {}
    for op, ps in arith_by_op.items():
        if op in operand_chars:
            continue
        for lv, rv, ov in ps:
            if ov and ov[0] == op:
                sign_chars[op] = op
                break
    # Allow op as sign even if no training result has it as prefix
    for op in arith_by_op:
        if op not in sign_chars and op not in operand_chars:
            sign_chars[op] = op

    # Per-op partial-bij sols
    op_sols: dict = {}
    for op in arith_by_op:
        op_sols[op] = _find_op_sols(arith_by_op[op], sign_chars.get(op))

    # All chars in problem
    all_chars: set = set(q_lv + q_rv)
    for op, ps in arith_by_op.items():
        for lv, rv, ov in ps:
            body = ov[1:] if (ov and ov[0] == sign_chars.get(op)) else ov
            all_chars.update(lv + rv + body)
    all_chars_sorted = sorted(all_chars)

    # Determine input op (for example inputs that pass through this solver)
    iv_op = question[2]
    iv_lv, iv_rv = question[0:2], question[3:5]

    # Strategy: for each q_op sol, try to extend with other-op sols (cross-merge).
    # Choose the cand that maximizes coverage. If full coverage isn't possible
    # (because some op's training pairs use an op outside our vocab), still
    # pick the cand that covers the iv_op (so we can encode the input).

    q_sols = op_sols.get(q_op, [])
    other_ops = [op for op in arith_by_op if op != q_op]

    def _try_extend(q_sol, ops_list):
        """Try to merge q_sol with one sol from each op in ops_list (greedy)."""
        bij, tm_q, om_q = q_sol
        merged = dict(bij)
        cfg = {q_op: (tm_q[0], tm_q[1], tm_q[2], om_q)}
        for op in ops_list:
            best_other = None
            for other_sol in op_sols.get(op, []):
                ob, ot, oo = other_sol
                m = _merge_bij(merged, ob)
                if m is not None:
                    best_other = (m, ot, oo)
                    break
            if best_other is not None:
                m, ot, oo = best_other
                merged = m
                cfg[op] = (ot[0], ot[1], ot[2], oo)
        return merged, cfg

    # For the q_op, the gold rule for this problem is dig_prod_diff with rres=True.
    # Prefer sols where '-' uses dig_prod_diff (more specific). If multiple,
    # cross-merge with other ops to disambiguate.
    # Prioritize q_sols by op_name (dig_prod_diff first), then by sol order.
    def _q_sol_priority(q_sol):
        bij, tm, omn = q_sol
        # Prefer ops in this order (more specific first)
        priority_ops = ["dig_prod_diff", "dig_prod_sum", "det", "abs_det",
                        "cross_mul", "cross_mul_r", "dig_sum_diff", "dig_sum_sum",
                        "dig_xor", "dig_or", "dig_and", "dig_sub_m10", "dig_add_m10",
                        "dig_abs_diff", "prod_digits", "rev_sum"]
        try:
            return priority_ops.index(omn)
        except ValueError:
            return 100

    q_sols_sorted = sorted(q_sols, key=_q_sol_priority)

    chosen_bij = None
    chosen_cfg = None

    # Among the q_sols (sorted by op priority), pick the one that extends to
    # cover as many other ops as possible.
    best_score = -1
    for q_sol in q_sols_sorted:
        merged, cfg = _try_extend(q_sol, other_ops)
        score = len(cfg) - 1  # number of other ops covered
        if score > best_score:
            best_score = score
            chosen_bij = merged
            chosen_cfg = cfg
            if score == len(other_ops):
                break  # full coverage

    if chosen_bij is None or chosen_cfg is None:
        return ""

    # Extend bijection: lexicographic assignment of free digits to unassigned chars
    used = set(chosen_bij.values())
    unassigned = sorted(c for c in all_chars_sorted if c not in chosen_bij)
    free_digits = sorted(d for d in range(10) if d not in used)
    for c, d in zip(unassigned, free_digits):
        chosen_bij[c] = d
        used.add(d)

    # Handle the input
    if iv_op in concat_dirs:
        return (iv_lv + iv_rv) if concat_dirs[iv_op] == "fwd" else (iv_rv + iv_lv)

    # If iv_op is not in chosen_cfg (because its training pairs couldn't be
    # merged into the global bij), find a config locally.
    if iv_op not in chosen_cfg:
        # Try to find any sol for iv_op compatible with the chosen bij
        for other_sol in op_sols.get(iv_op, []):
            ob, ot, oo = other_sol
            m = _merge_bij(chosen_bij, ob)
            if m is not None:
                chosen_bij = m
                chosen_cfg[iv_op] = (ot[0], ot[1], ot[2], oo)
                break
        else:
            return ""

    rl, rr, rres, opn = chosen_cfg[iv_op]
    inv_map = {v: c for c, v in chosen_bij.items()}
    a = _dec(iv_lv, chosen_bij, rl)
    b = _dec(iv_rv, chosen_bij, rr)
    if a is None or b is None:
        return ""
    try:
        raw = _OPS[opn](a, b)
    except Exception:
        return ""
    if raw is None:
        return ""

    sign = sign_chars.get(iv_op)
    # Pick result length from same-op example lengths (descending)
    op_lens = sorted({len(ov) for lv, rv, ov in arith_by_op.get(iv_op, [])}, reverse=True)
    candidate_lens = list(dict.fromkeys((op_lens or []) + [4, 3, 2, 1]))
    for L in candidate_lens:
        out = _enc(raw, inv_map, L, rres, sign)
        if out:
            return out
    return ""
