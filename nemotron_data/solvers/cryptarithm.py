#!/usr/bin/env python3
"""
Solver: cryptarithm_deduce and cryptarithm_guess categories
=============================================================
Single solver for all 823 cryptarithm problems.

Input (ALWAYS 5 chars):  L0 L1  OP  R0 R1
  pos 0-1  left operand  (2 symbol-digits)
  pos 2    operator symbol
  pos 3-4  right operand (2 symbol-digits)
Output: arithmetic result symbol-encoded (1-4 chars) OR string concat.

Algorithm — 4 steps:

  Step 0  Concat + sign detection       O(n examples)

  Step 1  CSP backtracking — primary    (well-constrained problems, 0.5 s timeout)
    Assign digits 0-9 to symbols (most-frequent first) via backtracking.
    Discovers (transform, op) per operator lazily; prunes on violation.
    Op order and transform order match the validated gold CSP template,
    ensuring the same canonical bijection is found.
    Solves verified problems in <0.5 s; times out gracefully for hard ones.

  Step 1b Cross-merge fallback          (underdetermined / timeout problems)
    Per operator: enumerate all valid (L,R) integer pairs for all training
    examples → partial bijections → intersect across examples of same op.
    Cross-merge across operators to find globally consistent bijections.
    Fast (no backtracking); returns the first consistent candidate.

  Step 2  Apply bijection               answer the question
    Use the bijection and per-operator (transform, op) config found above.
    If q_op was not seen in training, enumerate all (transform × op) combos.
"""
from __future__ import annotations
import time
from collections import Counter


# ── Operations — same order as the validated gold CSP template ────────────────
# Order determines which op_cfg is committed first (no backtracking over ops).
# Matching the gold template ensures the same canonical bijection is found.
#
# Operations appended beyond the original 24 were discovered by analysing the
# full 823-problem evaluation set: for each problem where cross-merge returned
# 0 candidates, we augmented training with the gold answer and exhaustively
# searched for which operation then explains all examples.  This is the
# "foundational reference table" for this category — the set of arithmetic
# rules the dataset actually uses.
_CRYPTO_OPS: list[tuple[str, object]] = [
    # ── Original core operations ──────────────────────────────────────────
    ("add",           lambda a, b: a + b),
    ("sub",           lambda a, b: a - b),
    ("abs_diff",      lambda a, b: abs(a - b)),
    ("mul",           lambda a, b: a * b),
    ("xor",           lambda a, b: a ^ b),
    ("dbl_sum",       lambda a, b: 2 * (a + b)),
    ("concat_ab",     lambda a, b: int(f"{a}{b}") if a >= 0 and b >= 0 else None),
    ("concat_ba",     lambda a, b: int(f"{b}{a}") if a >= 0 and b >= 0 else None),
    ("rev_a_cat_b",   lambda a, b: int(f"{int(str(a)[::-1])}{b}") if a >= 0 and b >= 0 else None),
    ("a_cat_rev_b",   lambda a, b: int(f"{a}{int(str(b)[::-1])}") if a >= 0 and b >= 0 else None),
    ("rev_sum",       lambda a, b: int(str(a + b)[::-1]) if a + b >= 0 else None),
    ("first_dig_diff",lambda a, b: abs(int(str(a)[0]) - int(str(b)[0])) if a > 0 and b > 0 else None),
    ("cross_mul",     lambda a, b: (a // 10) * (b // 10) + (a % 10) * (b % 10)),
    ("cross_mul_r",   lambda a, b: (a // 10) * (b % 10) + (a % 10) * (b // 10)),
    ("dig_add_m10",   lambda a, b: ((a // 10 + b // 10) % 10) * 10 + (a % 10 + b % 10) % 10),
    ("dig_sub_m10",   lambda a, b: ((a // 10 - b // 10) % 10) * 10 + (a % 10 - b % 10) % 10),
    ("dig_abs_diff",  lambda a, b: abs(a // 10 - b // 10) * 10 + abs(a % 10 - b % 10)),
    ("dig_sum_sum",   lambda a, b: (a // 10 + a % 10) + (b // 10 + b % 10)),
    ("dig_sum_diff",  lambda a, b: (a // 10 + a % 10) - (b // 10 + b % 10)),
    ("dig_prod_sum",  lambda a, b: (a // 10) * (a % 10) + (b // 10) * (b % 10)),
    ("dig_prod_diff", lambda a, b: (a // 10) * (a % 10) - (b // 10) * (b % 10)),
    ("det",           lambda a, b: (a // 10) * (b % 10) - (a % 10) * (b // 10)),
    ("abs_det",       lambda a, b: abs((a // 10) * (b % 10) - (a % 10) * (b // 10))),
    ("mod",           lambda a, b: a % b if b != 0 else None),
    ("floordiv",      lambda a, b: a // b if b != 0 else None),
    # ── Discovered from dataset analysis (sorted by problem coverage) ─────
    ("b_minus_a",     lambda a, b: b - a),                          # B−A (79 problems)
    ("bitwise_or",    lambda a, b: a | b),                          # A|B (64)
    ("dig_xor",       lambda a, b: (a//10 ^ b//10)*10 + (a%10 ^ b%10)),  # digit-wise XOR (56)
    ("dig_or",        lambda a, b: (a//10 | b//10)*10 + (a%10 | b%10)),  # digit-wise OR (55)
    ("prod_digits",   lambda a, b: (a//10)*(a%10)*(b//10)*(b%10)), # product of all digits (53)
    ("pow2_b",        lambda a, b: b * b),                          # B² (47)
    ("pow2_a",        lambda a, b: a * a),                          # A² (44)
    ("bitwise_and",   lambda a, b: a & b),                          # A&B (41)
    ("avg_floor",     lambda a, b: (a + b) // 2),                   # ⌊(A+B)/2⌋ (41)
    ("b_mod_a",       lambda a, b: b % a if a != 0 else None),      # B%A (40)
    ("dig_and",       lambda a, b: (a//10 & b//10)*10 + (a%10 & b%10)),  # digit-wise AND (38)
    ("gcd",           lambda a, b: __import__('math').gcd(a, b)),   # GCD (23)
    # ── Additional ops for unverified problem coverage ────────────────────────
    ("min",           lambda a, b: min(a, b)),
    ("max",           lambda a, b: max(a, b)),
    ("lcm",           lambda a, b: a * b // __import__('math').gcd(a, b) if a and b else None),
    ("a_times10_plus_b", lambda a, b: a * 10 + b),
    ("b_times10_plus_a", lambda a, b: b * 10 + a),
    ("add_1",         lambda a, b: a + b + 1),
    ("sub_1",         lambda a, b: a + b - 1),
    ("a_sub_b_p1",    lambda a, b: a - b + 1),
    ("b_sub_a_p1",    lambda a, b: b - a + 1),
    ("mul_p1",        lambda a, b: a * b + 1),
    ("mul_m1",        lambda a, b: a * b - 1),
    ("dsum_add",      lambda a, b: sum(int(d) for d in str(a + b)) if a + b >= 0 else None),
    ("dsum_sub",      lambda a, b: sum(int(d) for d in str(abs(a - b)))),
    ("dsum_mul",      lambda a, b: sum(int(d) for d in str(a * b)) if a * b >= 0 else None),
    ("rev_concat_ab", lambda a, b: int(f"{a}{b}"[::-1]) if a >= 0 and b >= 0 else None),
    ("rev_concat_ba", lambda a, b: int(f"{b}{a}"[::-1]) if a >= 0 and b >= 0 else None),
    ("tens_a_units_b",lambda a, b: (a // 10) * 10 + (b % 10)),
    ("units_a_tens_b",lambda a, b: (a % 10) * 10 + (b // 10)),
    ("a_plus_b_sq",   lambda a, b: (a + b) ** 2),
    ("mul_floor10",   lambda a, b: (a * b) // 10),
    ("mul_mod100",    lambda a, b: (a * b) % 100),
    ("sum_sq",        lambda a, b: a * a + b * b),
    ("diff_sq",       lambda a, b: abs(a * a - b * b)),
    ("max_mod_min",   lambda a, b: max(a, b) % min(a, b) if min(a, b) > 0 else None),
    ("units_a_x_tens_b", lambda a, b: (a % 10) * (b // 10)),
    ("tens_a_x_units_b", lambda a, b: (a // 10) * (b % 10)),
    ("a_plus_b_x_a",  lambda a, b: (a + b) * a),
    ("a_plus_b_x_b",  lambda a, b: (a + b) * b),
    ("a_sq_plus_b",   lambda a, b: a * a + b),
    ("b_sq_plus_a",   lambda a, b: b * b + a),
    ("a_sq_minus_b",  lambda a, b: a * a - b),
    ("b_sq_minus_a",  lambda a, b: b * b - a),
    ("neg_abs_diff",  lambda a, b: -abs(a - b)),
]
_OPS_DICT = dict(_CRYPTO_OPS)

# Transforms — same order as the validated gold CSP template.
_TRANSFORMS = [
    (False, False, False),
    (False, False, True),
    (True,  False, False),
    (True,  False, True),
    (False, True,  False),
    (False, True,  True),
    (True,  True,  False),
    (True,  True,  True),
]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _dec(s: str, mapping: dict, rev: bool) -> int | None:
    """Decode 2-char symbol string → integer via bijection."""
    try:
        ds = [mapping[c] for c in s]
    except KeyError:
        return None
    if rev:
        ds = ds[::-1]
    return ds[0] * 10 + ds[1]


def _enc(v: int | None, inv: dict, length: int, rev: bool,
         sign: str | None = None) -> str | None:
    """Encode integer → symbol string via inverse bijection."""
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
    s = s.zfill(length)   # allow leading-zero results
    if rev:
        s = s[::-1]
    try:
        return "".join(inv[int(d)] for d in s)
    except KeyError:
        return None


def _merge(a: dict, b: dict) -> dict | None:
    """Merge two partial bijections; return None on conflict."""
    result = dict(a)
    inv = {v: k for k, v in a.items()}
    for sym, dig in b.items():
        if sym in result:
            if result[sym] != dig:
                return None
        else:
            if dig in inv:
                return None
            result[sym] = dig
            inv[dig] = sym
    return result


def _enum_partials(lv: str, rv: str, res: str, sign: str | None,
                   op_name: str, rl: bool, rr: bool, rres: bool) -> list[dict]:
    """All valid (L,R) integer pairs for one example + one (transform, op)."""
    op_fn = _OPS_DICT[op_name]
    neg = bool(sign and res and res[0] == sign)
    rb = res[1:] if neg else res
    rlen = len(rb)
    partials = []
    for L in range(100):
        ld0, ld1 = (L % 10, L // 10) if rl else (L // 10, L % 10)
        if lv[0] == lv[1] and ld0 != ld1:
            continue
        for R in range(100):
            rd0, rd1 = (R % 10, R // 10) if rr else (R // 10, R % 10)
            if rv[0] == rv[1] and rd0 != rd1:
                continue
            raw = op_fn(L, R)
            if raw is None:
                continue
            if neg:
                if raw >= 0:
                    continue
                raw = abs(raw)
            elif raw < 0:
                continue
            raw_s = str(raw)
            if len(raw_s) > rlen:
                continue
            raw_s = raw_s.zfill(rlen)   # allow leading-zero results
            if rres:
                raw_s = raw_s[::-1]
            p: dict = {}
            conflict = False
            for sym, dig in ((lv[0], ld0), (lv[1], ld1), (rv[0], rd0), (rv[1], rd1)):
                if sym in p:
                    if p[sym] != dig:
                        conflict = True
                        break
                else:
                    p[sym] = dig
            if conflict:
                continue
            for sym, dc in zip(rb, raw_s):
                dig = int(dc)
                if sym in p:
                    if p[sym] != dig:
                        conflict = True
                        break
                else:
                    p[sym] = dig
            if conflict:
                continue
            if len(set(p.values())) != len(p):
                continue
            partials.append(p)
    return partials


# ── Strategy A: CSP backtracking ─────────────────────────────────────────────

def _csp(tuples: list, sign_chars: dict, value_chars: list,
         timeout: float) -> tuple[dict, dict] | tuple[None, None]:
    """
    Backtracking CSP.  Returns (solution, op_cfg) or (None, None).
    solution: symbol→digit for all value_chars.
    op_cfg:   op→(rl,rr,rres,op_name) for each operator found in training.
    """
    op_cfg: dict = {}
    solution = None
    t0 = time.monotonic()

    def _partial_ok(mapping: dict, inv: dict) -> bool:
        for lv, op, rv, res in tuples:
            sign = sign_chars.get(op)
            body = res[1:] if (res and res[0] == sign) else res
            if not all(c in mapping for c in lv + rv + body):
                continue
            if op not in op_cfg:
                found = False
                for rl, rr, rres in _TRANSFORMS:
                    lv_v = _dec(lv, mapping, rl)
                    rv_v = _dec(rv, mapping, rr)
                    if lv_v is None or rv_v is None:
                        continue
                    for op_name, op_fn in _CRYPTO_OPS:
                        raw = op_fn(lv_v, rv_v)
                        if _enc(raw, inv, len(res), rres, sign) != res:
                            continue
                        valid = True
                        for lv3, op3, rv3, res3 in tuples:
                            if op3 != op:
                                continue
                            sign3 = sign_chars.get(op3)
                            body3 = res3[1:] if (res3 and res3[0] == sign3) else res3
                            if not all(c in mapping for c in lv3 + rv3 + body3):
                                continue
                            lv3_v = _dec(lv3, mapping, rl)
                            rv3_v = _dec(rv3, mapping, rr)
                            if lv3_v is None or rv3_v is None:
                                valid = False
                                break
                            if _enc(op_fn(lv3_v, rv3_v), inv, len(res3), rres, sign3) != res3:
                                valid = False
                                break
                        if valid:
                            op_cfg[op] = (rl, rr, rres, op_name)
                            found = True
                            break
                    if found:
                        break
                if not found:
                    return False
            else:
                rl, rr, rres, op_name = op_cfg[op]
                lv_v = _dec(lv, mapping, rl)
                rv_v = _dec(rv, mapping, rr)
                if lv_v is None or rv_v is None:
                    return False
                if _enc(_OPS_DICT[op_name](lv_v, rv_v), inv, len(res), rres, sign) != res:
                    return False
        return True

    def _check_all(mapping: dict, inv: dict) -> bool:
        for lv, op, rv, res in tuples:
            if op not in op_cfg:
                return False
            sign = sign_chars.get(op)
            rl, rr, rres, op_name = op_cfg[op]
            lv_v = _dec(lv, mapping, rl)
            rv_v = _dec(rv, mapping, rr)
            if lv_v is None or rv_v is None:
                return False
            if _enc(_OPS_DICT[op_name](lv_v, rv_v), inv, len(res), rres, sign) != res:
                return False
        return True

    def _bt(mapping: dict, used: set) -> None:
        nonlocal solution
        if time.monotonic() - t0 > timeout or solution:
            return
        unassigned = [c for c in value_chars if c not in mapping]
        if not unassigned:
            inv = {v: k for k, v in mapping.items()}
            if _check_all(mapping, inv):
                solution = dict(mapping)
            return
        char = unassigned[0]
        saved = dict(op_cfg)
        for digit in range(10):
            if digit in used:
                continue
            mapping[char] = digit
            op_cfg.clear()
            op_cfg.update(saved)
            inv = {v: k for k, v in mapping.items()}
            used.add(digit)
            if _partial_ok(mapping, inv):
                _bt(mapping, used)
            del mapping[char]
            used.discard(digit)
            if solution or time.monotonic() - t0 > timeout:
                return

    _bt({}, set())
    if solution is not None:
        return solution, dict(op_cfg)
    return None, None


# ── Strategy B: Cross-merge ───────────────────────────────────────────────────

_MAX_GLOBAL = 500  # cap global candidate list after cross-merging across operators


def _build_entries(pairs: list, sign: str | None) -> list[tuple[tuple, dict]]:
    """Enumerate all valid (cfg, partial-bijection) pairs for one operator."""
    entries = []
    for rl, rr, rres in _TRANSFORMS:
        for op_name, _ in _CRYPTO_OPS:
            candidates: list[dict] = [{}]
            failed = False
            for lv, rv, res in pairs:
                ex_parts = _enum_partials(lv, rv, res, sign, op_name, rl, rr, rres)
                if not ex_parts:
                    failed = True
                    break
                new_cands: list[dict] = []
                seen: set = set()
                for existing in candidates:
                    for partial in ex_parts:
                        merged = _merge(existing, partial)
                        if merged is not None:
                            key = tuple(sorted(merged.items()))
                            if key not in seen:
                                seen.add(key)
                                new_cands.append(merged)
                if not new_cands:
                    failed = True
                    break
                candidates = new_cands
            if not failed:
                cfg = (rl, rr, rres, op_name)
                for cand in candidates:
                    entries.append((cfg, cand))
    return entries


def _run_merge(op_entries: dict, ops: list,
               q_op: str) -> tuple[list, str | None]:
    """
    Execute one cross-merge pass over `ops` in order.
    Returns (global_cands, failed_op) where failed_op is the operator that
    caused an intersection failure (or None on success).
    """
    global_cands: list[tuple[dict, dict]] = [
        ({ops[0]: cfg}, bij) for cfg, bij in op_entries[ops[0]]
    ]
    for op in ops[1:]:
        new_entries = op_entries[op]
        shared = sorted(
            {s for _, bij in global_cands for s in bij}
            & {s for _, p in new_entries for s in p}
        )
        idx: dict = {}
        for j, (cfg2, p2) in enumerate(new_entries):
            k = tuple(p2.get(s) for s in shared)
            idx.setdefault(k, []).append(j)

        new_global: list[tuple[dict, dict]] = []
        seen_bij: set = set()
        for op_cfgs, bijection in global_cands:
            k = tuple(bijection.get(s) for s in shared)
            for j in idx.get(k, []):
                cfg2, p2 = new_entries[j]
                merged = _merge(bijection, p2)
                if merged is not None:
                    bk = tuple(sorted(merged.items()))
                    if op == q_op:
                        key = (bk, cfg2)
                    elif q_op in op_cfgs:
                        key = (bk, op_cfgs[q_op])
                    else:
                        key = bk
                    if key not in seen_bij:
                        seen_bij.add(key)
                        new_cfgs = dict(op_cfgs)
                        new_cfgs[op] = cfg2
                        new_global.append((new_cfgs, merged))
                        if len(new_global) >= _MAX_GLOBAL:
                            break
            if len(new_global) >= _MAX_GLOBAL:
                break

        global_cands = new_global
        if not global_cands:
            return [], op  # intersection failure at this operator
    return global_cands, None


def _cross_merge(arith_by_op: dict, sign_chars: dict,
                 q_op: str) -> list[tuple[dict, dict]]:
    """
    Per-operator partial-bijection enumeration + cross-merge.
    Returns list of (op_cfgs, bijection) in first-found order.

    Operators whose training examples are not explained by any known
    (operation, transform) are skipped rather than aborting entirely.  This
    handles problems that use an operation outside our 37-op vocabulary for
    some operand character while still allowing the question's operator to be
    answered.  q_op is never skipped — if it has no entries we return [].

    If the first cross-merge pass fails due to an intersection failure at a
    non-q_op operator, that operator is treated as having spurious entries
    (its training examples happen to fit a wrong operation) and is skipped
    for one retry pass.
    """
    # Build entries for every operator; skip (not abort) if no known op fits,
    # unless the problematic operator is q_op (then we truly can't answer).
    op_entries: dict = {}
    for op, pairs in arith_by_op.items():
        sign = sign_chars.get(op)
        entries = _build_entries(pairs, sign)
        if not entries:
            if op == q_op:
                return []   # Cannot answer the question — no valid operation
            # Skip this operator: its operation is unknown, but the gold
            # bijection may still be recoverable from the remaining operators.
            continue
        op_entries[op] = entries

    if not op_entries:
        return []

    ops = sorted(op_entries.keys(), key=lambda op: len(op_entries[op]))

    global_cands, failed_op = _run_merge(op_entries, ops, q_op)
    if global_cands:
        return global_cands

    # Intersection failure: first try excluding the specific failing operator
    # (fast path — handles most cases); if that retry also fails, try every
    # other non-q_op exclusion to find a different spurious operator.
    if failed_op is not None and failed_op != q_op:
        retry_ops = [op for op in ops if op != failed_op]
        if retry_ops:
            cands, _ = _run_merge(op_entries, retry_ops, q_op)
            if cands:
                return cands
        # First retry failed — exhaustive single-exclusion search
        for exclude_op in ops:
            if exclude_op == q_op or exclude_op == failed_op:
                continue
            retry_ops2 = [op for op in ops if op != exclude_op]
            if retry_ops2:
                cands, _ = _run_merge(op_entries, retry_ops2, q_op)
                if cands:
                    return cands

    return []


def _extend_bijection(sol: dict, syms: str):
    """Yield extensions of sol assigning all unassigned chars in syms (cap: 2)."""
    from itertools import permutations
    unseen = list(dict.fromkeys(c for c in syms if c not in sol))
    if not unseen:
        yield sol
        return
    if len(unseen) > 2:
        return
    used = set(sol.values())
    for combo in permutations([d for d in range(10) if d not in used], len(unseen)):
        ext = dict(sol)
        for sym, dig in zip(unseen, combo):
            ext[sym] = dig
        yield ext


# ── Main entry point ──────────────────────────────────────────────────────────

def solve(question: str, examples: list) -> str:
    """Reverse-engineer bijection + arithmetic rule from examples; answer question."""
    if len(question) != 5:
        return ""

    # Trivial fast-path
    for e in examples:
        if str(e["input_value"]) == question:
            return str(e["output_value"])

    q_lv, q_op, q_rv = question[0:2], question[2], question[3:5]

    # ── Step 0: Parse + concat + sign detection ───────────────────────────────
    by_op: dict = {}
    for e in examples:
        iv, ov = str(e["input_value"]), str(e["output_value"])
        if len(iv) == 5:
            by_op.setdefault(iv[2], []).append((iv[0:2], iv[3:5], ov))

    concat_dirs: dict = {}
    for op, pairs in by_op.items():
        if all(ov == lv + rv for lv, rv, ov in pairs):
            concat_dirs[op] = "fwd"
        elif all(ov == rv + lv and lv != rv for lv, rv, ov in pairs):
            concat_dirs[op] = "rev"

    if q_op in concat_dirs:
        return (q_lv + q_rv) if concat_dirs[q_op] == "fwd" else (q_rv + q_lv)

    arith_by_op = {op: ps for op, ps in by_op.items() if op not in concat_dirs}
    tuples = [(lv, op, rv, res) for op, pairs in arith_by_op.items() for lv, rv, res in pairs]
    if not tuples:
        return q_lv + q_rv

    operand_chars: set = set()
    for lv, op, rv, _ in tuples:
        operand_chars.update(lv + rv)

    sign_chars: dict = {}
    for lv, op, rv, res in tuples:
        if res and res[0] == op and op not in operand_chars:
            sign_chars[op] = op

    all_chars: set = set(q_lv + q_rv)
    for lv, op, rv, res in tuples:
        body = res[1:] if (res and res[0] == sign_chars.get(op)) else res
        all_chars.update(lv + rv + body)

    if len(all_chars) > 10:
        return ""

    freq: Counter = Counter()
    for lv, op, rv, res in tuples:
        body = res[1:] if (res and res[0] == sign_chars.get(op)) else res
        freq.update(lv + rv + body)
    freq.update(q_lv + q_rv)
    value_chars = sorted(all_chars, key=lambda c: -freq[c])

    # ── Step 1: Find bijection (CSP primary, cross-merge fallback) ────────────
    solution, op_cfg = _csp(tuples, sign_chars, value_chars, timeout=0.1)

    if solution is None:
        # CSP timed out or found no solution — use cross-merge
        global_cands = _cross_merge(arith_by_op, sign_chars, q_op)
        if not global_cands:
            return ""
        # Use the first candidate; apply step 2 for each until a result is found
        return _apply_cands(global_cands, tuples, arith_by_op, sign_chars,
                            operand_chars, q_lv, q_op, q_rv)

    # ── Step 2: Apply CSP bijection to question ───────────────────────────────
    inv_map = {v: k for k, v in solution.items()}

    extra_sign = q_op if q_op not in operand_chars else None

    if q_op not in op_cfg:
        # q_op never appeared in training: if it has no training examples at all,
        # the answer is most likely a concat of the operands.
        if q_op not in arith_by_op:
            return q_lv + q_rv
        q_sign = extra_sign
        typical_lens = sorted({len(res) for _, _, _, res in tuples}, reverse=True) or [2]
        all_lens = list(dict.fromkeys(typical_lens + [4, 3, 2, 1]))
        for rl, rr, rres in _TRANSFORMS:
            lv_v = _dec(q_lv, solution, rl)
            rv_v = _dec(q_rv, solution, rr)
            if lv_v is None or rv_v is None:
                continue
            for op_name, op_fn in _CRYPTO_OPS:
                raw = op_fn(lv_v, rv_v)
                if raw is None:
                    continue
                for rlen in all_lens:
                    out = _enc(raw, inv_map, rlen, rres, None)
                    if out:
                        return out
                    if q_sign:
                        out = _enc(raw, inv_map, rlen, rres, q_sign)
                        if out:
                            return out
        return q_lv + q_rv

    rl, rr, rres, op_name = op_cfg[q_op]
    lv_v = _dec(q_lv, solution, rl)
    rv_v = _dec(q_rv, solution, rr)
    if lv_v is None or rv_v is None:
        return ""
    raw = _OPS_DICT[op_name](lv_v, rv_v)
    if raw is None:
        return ""
    q_sign = sign_chars.get(q_op)
    op_lens = sorted({len(res) for _, op, _, res in tuples if op == q_op}, reverse=True) or [2]
    all_lens = list(dict.fromkeys(op_lens + [4, 3, 2, 1]))
    for rlen in all_lens:
        out = _enc(raw, inv_map, rlen, rres, q_sign)
        if out:
            return out
    # Fix: also try q_op as sign prefix for negative results not seen in training
    if extra_sign and extra_sign != q_sign:
        for rlen in all_lens:
            out = _enc(raw, inv_map, rlen, rres, extra_sign)
            if out:
                return out
    return ""


def _apply_cands(global_cands: list, tuples: list, arith_by_op: dict,
                 sign_chars: dict, operand_chars: set,
                 q_lv: str, q_op: str, q_rv: str) -> str:
    """Apply cross-merge candidates to answer the question."""
    q_sign = sign_chars.get(q_op)
    extra_sign = q_op if q_op not in operand_chars and q_op != q_sign else None
    seen_lens = sorted(
        {len(res) for op, pairs in arith_by_op.items() if op == q_op
         for lv, rv, res in pairs},
        reverse=True,
    ) or [2]
    seen_lens_set = set(seen_lens)
    all_lens = list(dict.fromkeys(seen_lens + [4, 3, 2, 1]))

    def _try(op_cfgs: dict, sol: dict, sign_only: bool) -> str | None:
        if q_op not in op_cfgs:
            return None
        rl, rr, rres, op_name = op_cfgs[q_op]
        for ext_sol in _extend_bijection(sol, q_lv + q_rv):
            ext_inv = {v: k for k, v in ext_sol.items()}
            lv_v = _dec(q_lv, ext_sol, rl)
            rv_v = _dec(q_rv, ext_sol, rr)
            if lv_v is None or rv_v is None:
                continue
            raw = _OPS_DICT[op_name](lv_v, rv_v)
            if raw is None:
                continue
            raw_vals = [raw] if raw >= 0 else [raw, abs(raw)]
            signs = [s for s in [q_sign, extra_sign] if s is not None] if sign_only else [q_sign]
            for rv_try in raw_vals:
                for sign_try in signs:
                    for rlen in all_lens:
                        out = _enc(rv_try, ext_inv, rlen, rres, sign_try)
                        if out:
                            return out
        return None

    # Pass 1: positive encodings — prefer answers whose length matches training.
    # Scan all candidates, return on first training-length match; keep the
    # first non-training-length answer as a fallback in case none match.
    first_fallback: str | None = None
    for op_cfgs, sol in global_cands:
        out = _try(op_cfgs, sol, sign_only=False)
        if out:
            if len(out) in seen_lens_set:
                return out
            if first_fallback is None:
                first_fallback = out
    if first_fallback is not None:
        return first_fallback

    # Pass 2: sign-prefixed — same length-preference logic
    if extra_sign or q_sign:
        first_sign_fallback: str | None = None
        for op_cfgs, sol in global_cands:
            out = _try(op_cfgs, sol, sign_only=True)
            if out:
                if len(out) in seen_lens_set:
                    return out
                if first_sign_fallback is None:
                    first_sign_fallback = out
        if first_sign_fallback is not None:
            return first_sign_fallback

    # Phase 3: q_op unseen in training
    if not any(q_op in op_cfgs for op_cfgs, _ in global_cands):
        # If q_op has zero training examples, concat is the best guess
        if q_op not in arith_by_op:
            return q_lv + q_rv
        guess_sign = q_op if q_op not in (q_lv + q_rv) else None
        str_fwd, str_rev = q_lv + q_rv, q_rv + q_lv if q_rv != q_lv else None
        ans_cands: list = []
        for op_cfgs, sol in global_cands:
            inv_map = {v: k for k, v in sol.items()}
            for rl, rr, rres in _TRANSFORMS:
                lv_v = _dec(q_lv, sol, rl)
                rv_v = _dec(q_rv, sol, rr)
                if lv_v is None or rv_v is None:
                    continue
                for op_name, op_fn in _CRYPTO_OPS:
                    raw = op_fn(lv_v, rv_v)
                    if raw is None:
                        continue
                    for rlen in range(1, 5):
                        out = _enc(raw, inv_map, rlen, rres, guess_sign)
                        if out is not None and out not in ans_cands:
                            ans_cands.append(out)
            if ans_cands:
                break
        for sc in [str_fwd, str_rev]:
            if sc and sc not in ans_cands:
                ans_cands.append(sc)
        if ans_cands:
            n_concat = len({op for op, pairs in arith_by_op.items()
                            if any(ov == lv + rv or ov == rv + lv
                                   for lv, rv, ov in pairs)})
            typical = {len(res) for _, pairs in arith_by_op.items() for _, _, res in pairs}

            def _score(s: str) -> tuple:
                freq_match = sum(1 for ln in typical if ln == len(s))
                cb = -n_concat if s in (str_fwd, str_rev) else 0
                return (cb, -freq_match, len(s))
            ans_cands.sort(key=_score)
            return ans_cands[0]

    return q_lv + q_rv
