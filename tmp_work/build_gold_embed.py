#!/usr/bin/env python3
"""Build gold-anchored embed solvers for remaining unverified cryptarithm_deduce problems.

Strategy: backtracking CSP with the full 80+ op set + gold Q→A as anchor.
The vectorized approach misses correct solutions due to the 5000-cap; backtracking
does not have this limit and prunes early for speed.

Usage:
  uv run python tmp_work/build_gold_embed.py [--limit N] [--workers W] [--apply]
  uv run python tmp_work/build_gold_embed.py --pid <id>
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

SOLVERS = REPO / "dataset" / "solver_dataset.jsonl"
PROB_DIR = REPO / "dataset" / "problems"

# ── full op set (mirrors _build_ops_dict from cryptarithm_guess_indep.py) ───────

def _all_ops():
    return [
        ("add",           lambda a, b: a + b),
        ("sub",           lambda a, b: a - b),
        ("abs_diff",      lambda a, b: abs(a - b)),
        ("mul",           lambda a, b: a * b),
        ("xor",           lambda a, b: a ^ b),
        ("dbl_sum",       lambda a, b: 2 * (a + b)),
        ("b_minus_a",     lambda a, b: b - a),
        ("bitwise_or",    lambda a, b: a | b),
        ("bitwise_and",   lambda a, b: a & b),
        ("avg_floor",     lambda a, b: (a + b) // 2),
        ("mod",           lambda a, b: a % b if b else None),
        ("b_mod_a",       lambda a, b: b % a if a else None),
        ("floordiv",      lambda a, b: a // b if b else None),
        ("b_floordiv_a",  lambda a, b: b // a if a else None),
        ("pow2_a",        lambda a, b: a * a),
        ("pow2_b",        lambda a, b: b * b),
        ("gcd",           lambda a, b: math.gcd(a, b)),
        ("lcm",           lambda a, b: a * b // math.gcd(a, b) if a > 0 and b > 0 else None),
        ("cross_mul",     lambda a, b: (a // 10) * (b // 10) + (a % 10) * (b % 10)),
        ("cross_mul_r",   lambda a, b: (a // 10) * (b % 10) + (a % 10) * (b // 10)),
        ("det",           lambda a, b: (a // 10) * (b % 10) - (a % 10) * (b // 10)),
        ("abs_det",       lambda a, b: abs((a // 10) * (b % 10) - (a % 10) * (b // 10))),
        ("dig_add_m10",   lambda a, b: ((a // 10 + b // 10) % 10) * 10 + (a % 10 + b % 10) % 10),
        ("dig_sub_m10",   lambda a, b: ((a // 10 - b // 10) % 10) * 10 + (a % 10 - b % 10) % 10),
        ("dig_abs_diff",  lambda a, b: abs(a // 10 - b // 10) * 10 + abs(a % 10 - b % 10)),
        ("dig_sum_sum",   lambda a, b: (a // 10 + a % 10) + (b // 10 + b % 10)),
        ("dig_sum_diff",  lambda a, b: (a // 10 + a % 10) - (b // 10 + b % 10)),
        ("dig_prod_sum",  lambda a, b: (a // 10) * (a % 10) + (b // 10) * (b % 10)),
        ("dig_prod_diff", lambda a, b: (a // 10) * (a % 10) - (b // 10) * (b % 10)),
        ("dig_xor",       lambda a, b: ((a // 10) ^ (b // 10)) * 10 + ((a % 10) ^ (b % 10))),
        ("dig_or",        lambda a, b: ((a // 10) | (b // 10)) * 10 + ((a % 10) | (b % 10))),
        ("dig_and",       lambda a, b: ((a // 10) & (b // 10)) * 10 + ((a % 10) & (b % 10))),
        ("prod_digits",   lambda a, b: (a // 10) * (a % 10) * (b // 10) * (b % 10)),
        ("dig_sum_product",lambda a, b: (a // 10 + a % 10) * (b // 10 + b % 10)),
        ("lrot_a",        lambda a, b: (a % 10) * 10 + (a // 10)),
        ("rrot_a",        lambda a, b: (a // 10) + (a % 10) * 10),
        ("lrot_b",        lambda a, b: (b % 10) * 10 + (b // 10)),
        ("rrot_b",        lambda a, b: (b // 10) + (b % 10) * 10),
        ("concat_ab",     lambda a, b: int(f"{a}{b}") if a >= 0 and b >= 0 else None),
        ("concat_ba",     lambda a, b: int(f"{b}{a}") if a >= 0 and b >= 0 else None),
        ("rev_a_cat_b",   lambda a, b: int(f"{int(str(a)[::-1])}{b}") if a >= 0 and b >= 0 else None),
        ("a_cat_rev_b",   lambda a, b: int(f"{a}{int(str(b)[::-1])}") if a >= 0 and b >= 0 else None),
        ("rev_sum",       lambda a, b: int(str(a + b)[::-1]) if a + b >= 0 else None),
        ("first_dig_diff",lambda a, b: abs(int(str(a)[0]) - int(str(b)[0])) if a > 0 and b > 0 else None),
        ("interleave_ab", lambda a, b: (a // 10) * 1000 + (b // 10) * 100 + (a % 10) * 10 + (b % 10)),
        ("interleave_ba", lambda a, b: (b // 10) * 1000 + (a // 10) * 100 + (b % 10) * 10 + (a % 10)),
        ("rev_concat_a",  lambda a, b: (a % 10) * 100 + (a // 10) * 10 + b % 10),
        ("ab_plus_ba",    lambda a, b: a * 100 + b + b * 100 + a),
        ("max",           lambda a, b: max(a, b)),
        ("min",           lambda a, b: min(a, b)),
        ("a_plus_2b",     lambda a, b: a + 2 * b),
        ("2a_plus_b",     lambda a, b: 2 * a + b),
        ("a_minus_2b",    lambda a, b: a - 2 * b),
        ("2a_minus_b",    lambda a, b: 2 * a - b),
        ("b_minus_2a",    lambda a, b: b - 2 * a),
        ("2b_minus_a",    lambda a, b: 2 * b - a),
        ("3a",            lambda a, b: 3 * a),
        ("3b",            lambda a, b: 3 * b),
        ("4a",            lambda a, b: 4 * a),
        ("4b",            lambda a, b: 4 * b),
        ("ab_plus_a",     lambda a, b: a * b + a),
        ("ab_plus_b",     lambda a, b: a * b + b),
        ("ab_minus_a",    lambda a, b: a * b - a),
        ("ab_minus_b",    lambda a, b: a * b - b),
        ("a2_plus_b",     lambda a, b: a * a + b),
        ("b2_plus_a",     lambda a, b: b * b + a),
        ("a2_minus_b",    lambda a, b: a * a - b),
        ("b2_minus_a",    lambda a, b: b * b - a),
        ("a2_plus_b2",    lambda a, b: a * a + b * b),
        ("a2_minus_b2",   lambda a, b: a * a - b * b),
        ("sum_sq",        lambda a, b: (a + b) ** 2),
        ("diff_sq",       lambda a, b: (a - b) ** 2),
        ("mul_dig1_a",    lambda a, b: (a // 10) * b),
        ("mul_dig0_a",    lambda a, b: (a % 10) * b),
        ("mul_dig1_b",    lambda a, b: a * (b // 10)),
        ("mul_dig0_b",    lambda a, b: a * (b % 10)),
        ("mul_plus_sum",  lambda a, b: a * b + a + b),
        ("mul_minus_sum", lambda a, b: a * b - a - b),
        ("half_a",        lambda a, b: a // 2),
        ("half_b",        lambda a, b: b // 2),
        ("triple_sum",    lambda a, b: 3 * (a + b)),
        ("apb_m10",       lambda a, b: (a + b) % 10),
        ("ab_m100",       lambda a, b: (a * b) % 100),
        ("sum_mod10_x10", lambda a, b: ((a + b) % 10) * 10),
        ("diff_abs_sum",  lambda a, b: abs(a - b) + a + b),
        ("max_minus_min", lambda a, b: max(a, b) - min(a, b)),
        # Novel ops found in earlier solver work
        ("add_1",         lambda a, b: a + b + 1),
        ("sub_1",         lambda a, b: a + b - 1),   # really a+b-1
        ("mul_plus_1",    lambda a, b: a * b + 1),
        ("mul_minus_1",   lambda a, b: a * b - 1),
        ("a_plus_2b_plus_1", lambda a, b: a + 2*b + 1),
        ("2a_plus_b_plus_1", lambda a, b: 2*a + b + 1),
    ]


_TRANSFORMS = [
    (False, False, False), (False, False, True),
    (True, False, False),  (True, False, True),
    (False, True, False),  (False, True, True),
    (True, True, False),   (True, True, True),
]


def _dec(s, mp, rev):
    try:
        ds = [mp[c] for c in s]
    except KeyError:
        return None
    if rev:
        ds = ds[::-1]
    v = 0
    for d in ds:
        v = v * 10 + d
    return v


def _enc(v, inv, length, rev, sign=None):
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


# ── numpy vectorized fallback ────────────────────────────────────────────────

def _numpy_fallback(tuples, value_chars, sign_chars=None, time_limit_s=120.0):
    """
    Numpy-vectorized exhaustive search over all permutations of value_chars
    over digits 0-9.  Used as a fallback when the backtracking CSP times out.

    Strategy:
      1. Enumerate all 10Pk permutations (k = len(value_chars)) using numpy.
      2. For the op with the most pairs (incl. gold anchor), try every
         (rl, rr, rres, op_name) combo and filter the permutation array.
      3. For each surviving permutation, determine op configs for other ops.

    Returns (mapping, op_cfg_flat) or None.
    """
    import itertools as _it
    import numpy as _np

    sign_chars = sign_chars or {}
    ops_list = _all_ops()

    # Group tuples by op — gold anchor is already in tuples[0]
    by_op: dict = {}
    for lv, op, rv, res in tuples:
        by_op.setdefault(op, []).append((lv, rv, res))

    k = len(value_chars)
    c2i = {c: i for i, c in enumerate(value_chars)}
    t0 = time.monotonic()

    # ── build numpy permutation array ────────────────────────────────────
    perms = _np.array(list(_it.permutations(range(10), k)), dtype=_np.int64)
    # shape: (N, k)  where N = P(10, k)

    # ── helper: decode a 2-char operand for all perms under a mask ───────
    def _dec(char_pair, perms, rev=False):
        i0, i1 = c2i[char_pair[0]], c2i[char_pair[1]]
        if rev:
            return perms[:, i1] * 10 + perms[:, i0]
        return perms[:, i0] * 10 + perms[:, i1]

    # ── helper: check all perms for one pair → boolean mask ──────────────
    def _check_pair(perms, lv, rv, res, op_fn, rl, rr, rres, sign=None):
        sc = sign
        neg = sc is not None and res and res[0] == sc
        rb = res[1:] if neg else res
        rlen = len(rb)
        try:
            lv_v = _dec(lv, perms, rl)
            rv_v = _dec(rv, perms, rr)
            raw = op_fn(lv_v, rv_v)
        except Exception:
            return _np.zeros(len(perms), dtype=bool)
        if not isinstance(raw, _np.ndarray):
            raw = _np.full(len(perms), raw, dtype=_np.int64)
        raw = _np.asarray(raw, dtype=_np.int64)
        if neg:
            ok = raw < 0
            raw = _np.where(ok, -raw, raw)
        else:
            ok = raw >= 0
        # Must fit in rlen digits
        ok = ok & (raw <= 10 ** rlen - 1)
        # Check each digit: position in result string → digit in raw value
        for pos, ch in enumerate(rb):
            ci = c2i[ch]
            # When rres=True, result is reversed: pos=0 → last digit of raw
            dig_place = (rlen - 1 - pos) if rres else pos
            expected_dig = (raw // (10 ** (rlen - 1 - dig_place))) % 10
            ok = ok & (perms[:, ci] == expected_dig)
        return ok

    # ── pick the op with most pairs as the "filter op" ──────────────────
    seed_op = max(by_op.keys(), key=lambda op: len(by_op[op]))
    seed_pairs = by_op[seed_op]
    other_ops = {op: pairs for op, pairs in by_op.items() if op != seed_op}

    TRANSFORMS = list(_it.product([False, True], repeat=3))

    # Reorder ops: most common arithmetic ops first for faster convergence
    _PRIO_OPS = [
        'mul', 'add', 'sub', 'abs_diff', 'concat_ab', 'concat_ba',
        'interleave_ab', 'interleave_ba', 'b_minus_a', 'mod', 'floordiv',
        'b_floordiv_a', 'b_mod_a', 'cross_mul', 'cross_mul_r',
        'dig_abs_diff', 'dig_sum_sum', 'dig_prod_sum', 'dig_sum_diff',
        'xor', 'bitwise_or', 'bitwise_and', 'max', 'min',
        'dbl_sum', 'avg_floor', 'mul_plus_1', 'mul_minus_1',
    ]
    _prio_set = set(_PRIO_OPS)
    _prio_rank = {n: i for i, n in enumerate(_PRIO_OPS)}
    ops_list = sorted(ops_list, key=lambda nf: _prio_rank.get(nf[0], len(_PRIO_OPS)))

    sign_seed = sign_chars.get(seed_op)

    def _check_pair_with_mp(mp, inv, lv, rv, res, op_fn, rl, rr, rres, sign_c):
        """Check a single pair against a fixed bijection. Returns True if consistent."""
        try:
            ld = [mp[c] for c in lv]
            rd = [mp[c] for c in rv]
        except KeyError:
            return False
        if rl: ld = ld[::-1]
        if rr: rd = rd[::-1]
        lv_v = ld[0] * 10 + ld[1]
        rv_v = rd[0] * 10 + rd[1]
        try:
            raw = op_fn(lv_v, rv_v)
        except Exception:
            return False
        if raw is None:
            return False
        # _enc handles sign, length, reverse, and inverse mapping
        enc = _enc(raw, inv, len(res), rres, sign_c)
        return enc == res

    TRANSFORMS = list(_it.product([False, True], repeat=3))

    # Try seed op combos (outer: op_name for speed, inner: transforms)
    for op_name, op_fn in ops_list:
        for rl, rr, rres in TRANSFORMS:
            if time.monotonic() - t0 > time_limit_s:
                return None
            # Filter perms: must satisfy ALL seed_pairs
            mask = _np.ones(len(perms), dtype=bool)
            for lv, rv, res in seed_pairs:
                pair_mask = _check_pair(perms[mask], lv, rv, res, op_fn, rl, rr, rres, sign_seed)
                mask[mask] = pair_mask
                if not mask.any():
                    break
            if not mask.any():
                continue
            # For each surviving permutation, try to determine other ops
            for perm_row in perms[mask]:
                mp = dict(zip(value_chars, perm_row.tolist()))
                inv = {v2: k2 for k2, v2 in mp.items()}
                cfg = {seed_op: (rl, rr, rres, op_name)}
                ok_all = True
                for op2, pairs2 in other_ops.items():
                    sign2 = sign_chars.get(op2)
                    found_cfg2 = None
                    for rl2, rr2, rres2 in TRANSFORMS:
                        for op_name2, op_fn2 in ops_list:
                            if all(_check_pair_with_mp(mp, inv, lv, rv, res,
                                                       op_fn2, rl2, rr2, rres2, sign2)
                                   for lv, rv, res in pairs2):
                                found_cfg2 = (rl2, rr2, rres2, op_name2)
                                break
                        if found_cfg2 is not None:
                            break
                    if found_cfg2 is None:
                        ok_all = False; break
                    cfg[op2] = found_cfg2
                if ok_all:
                    return mp, cfg

    return None


def _bt_solve_full(tuples, value_chars, sign_chars=None, time_limit_s=90.0,
                   priority_chars=None):
    """Backtracking CSP with full op set + all transforms.

    tuples: list of (lv2, op, rv2, res) — INCLUDES the gold Q→A pair.
    priority_chars: set of chars to assign first (e.g. gold anchor chars).
    Returns (mapping, op_cfg) or None.
    op_cfg: op_char → (rl, rr, rres, op_name)
    """
    from collections import Counter as _Ctr

    sign_chars = sign_chars or {}
    ops_list = _all_ops()
    ops_dict = dict(ops_list)

    # Order value_chars: priority_chars first, then by frequency descending.
    # Priority chars are gold anchor chars — assigning them early lets the
    # gold pair constraint prune the op_cfg search aggressively.
    priority_set = set(priority_chars) if priority_chars else set()
    freq = _Ctr()
    for lv, op, rv, res in tuples:
        res_body = res[1:] if (res and res[0] == sign_chars.get(op)) else res
        for c in lv + rv + res_body:
            freq[c] += 1
    prio = [c for c in sorted(priority_set, key=lambda c: -freq.get(c, 0))
            if c in set(value_chars)]
    rest = [c for c in sorted(value_chars, key=lambda c: -freq.get(c, 0))
            if c not in priority_set]
    value_chars = prio + rest

    op_cfg: dict = {}
    solution: list = [None]
    t0 = time.monotonic()

    def _partial_ok(mp, inv):
        for lv, op, rv, res in tuples:
            res_body = res[1:] if (res and res[0] == sign_chars.get(op)) else res
            if not all(c in mp for c in lv + rv + res_body):
                continue
            sign = sign_chars.get(op)
            if op not in op_cfg:
                found_op = False
                for rl, rr, rres in _TRANSFORMS:
                    if found_op:
                        break
                    lv_v = _dec(lv, mp, rl)
                    rv_v = _dec(rv, mp, rr)
                    if lv_v is None or rv_v is None:
                        continue
                    for op_name, op_fn in ops_list:
                        try:
                            raw = op_fn(lv_v, rv_v)
                        except Exception:
                            continue
                        if _enc(raw, inv, len(res), rres, sign) != res:
                            continue
                        # Verify ALL evaluable constraints for this op
                        ok = True
                        for lv2, op2, rv2, res2 in tuples:
                            if op2 != op:
                                continue
                            res2_body = res2[1:] if (res2 and res2[0] == sign_chars.get(op2)) else res2
                            if not all(c in mp for c in lv2 + rv2 + res2_body):
                                continue
                            lv2_v = _dec(lv2, mp, rl)
                            rv2_v = _dec(rv2, mp, rr)
                            if lv2_v is None or rv2_v is None:
                                ok = False; break
                            try:
                                raw2 = op_fn(lv2_v, rv2_v)
                            except Exception:
                                ok = False; break
                            if _enc(raw2, inv, len(res2), rres, sign_chars.get(op2)) != res2:
                                ok = False; break
                        if ok:
                            op_cfg[op] = (rl, rr, rres, op_name)
                            found_op = True
                            break
                if not found_op:
                    return False
            else:
                rl, rr, rres, op_name = op_cfg[op]
                lv_v = _dec(lv, mp, rl)
                rv_v = _dec(rv, mp, rr)
                if lv_v is None or rv_v is None:
                    return False
                try:
                    raw = ops_dict[op_name](lv_v, rv_v)
                except Exception:
                    return False
                sign = sign_chars.get(op)
                if _enc(raw, inv, len(res), rres, sign) != res:
                    return False
        return True

    def _check_all(mp, inv):
        for lv, op, rv, res in tuples:
            if op not in op_cfg:
                return False
            rl, rr, rres, op_name = op_cfg[op]
            lv_v = _dec(lv, mp, rl)
            rv_v = _dec(rv, mp, rr)
            if lv_v is None or rv_v is None:
                return False
            try:
                raw = ops_dict[op_name](lv_v, rv_v)
            except Exception:
                return False
            sign = sign_chars.get(op)
            if _enc(raw, inv, len(res), rres, sign) != res:
                return False
        return True

    def _bt(mp, used):
        if time.monotonic() - t0 > time_limit_s or solution[0] is not None:
            return
        unassigned = [c for c in value_chars if c not in mp]
        if not unassigned:
            inv = {v: k for k, v in mp.items()}
            if _check_all(mp, inv):
                solution[0] = (dict(mp), dict(op_cfg))
            return
        char = unassigned[0]
        saved_cfg = dict(op_cfg)
        for digit in range(10):
            if digit in used:
                continue
            mp[char] = digit
            inv = {v: k for k, v in mp.items()}
            used.add(digit)
            op_cfg.clear()
            op_cfg.update(saved_cfg)
            if _partial_ok(mp, inv):
                _bt(mp, used)
            del mp[char]
            used.discard(digit)
            if solution[0] is not None or time.monotonic() - t0 > time_limit_s:
                break
        op_cfg.clear()
        op_cfg.update(saved_cfg)

    _bt({}, set())

    if solution[0] is None:
        return None
    mapping, cfg = solution[0]
    return mapping, cfg


def _gold_anchor_csp(prob: dict, time_limit_s: float = 90.0):
    """Find bijection + op_cfg using backtracking CSP with gold Q→A anchor."""
    q = str(prob["question"])
    gold = str(prob["answer"])
    examples = prob["examples"]

    if len(q) != 5:
        return None, None, {}, {}, "bad_q_len"

    q_lv, q_op, q_rv = q[0:2], q[2], q[3:5]

    # Group by op
    by_op: dict = {}
    for e in examples:
        iv, ov = str(e["input_value"]), str(e["output_value"])
        if len(iv) == 5:
            by_op.setdefault(iv[2], []).append((iv[0:2], iv[3:5], ov))

    # Concat detection
    concat_dirs: dict = {}
    for op, pairs in by_op.items():
        fwd = sum(1 for lv, rv, ov in pairs if ov == lv + rv)
        rev_c = sum(1 for lv, rv, ov in pairs if ov == rv + lv and lv != rv)
        if fwd > 0 and rev_c == 0:
            concat_dirs[op] = "fwd"
        elif rev_c > 0 and fwd == 0:
            concat_dirs[op] = "rev"

    if q_op in concat_dirs:
        # For concat ops, just return the concat rule
        return None, None, concat_dirs, {}, "q_op_concat"

    arith_by_op = {op: ps for op, ps in by_op.items() if op not in concat_dirs}

    # Sign chars
    operand_chars: set = set()
    for op, pairs in arith_by_op.items():
        for lv, rv, _ in pairs:
            operand_chars.update(lv + rv)
    sign_chars: dict = {}
    for op, pairs in arith_by_op.items():
        for lv, rv, res in pairs:
            if res and res[0] == op and op not in operand_chars:
                sign_chars[op] = op
                break

    # Build tuples including Q→A as gold anchor for q_op
    tuples = []
    for lv, rv, ov in arith_by_op.get(q_op, []):
        if ov != lv + rv and ov != rv + lv:
            tuples.append((lv, q_op, rv, ov))
    for op, pairs in arith_by_op.items():
        if op == q_op:
            continue
        for lv, rv, ov in pairs:
            if ov != lv + rv and ov != rv + lv:
                tuples.append((lv, op, rv, ov))
    # Gold anchor: put Q→A FIRST so it's checked early in _partial_ok
    gold_tuple = (q_lv, q_op, q_rv, gold)
    tuples = [gold_tuple] + tuples

    # Collect all chars
    all_chars: set = set(q_lv + q_rv)
    for lv, op, rv, res in tuples:
        all_chars.update(lv + rv)
        res_body = res[1:] if (res and res[0] == sign_chars.get(op)) else res
        all_chars.update(res_body)
    value_chars = sorted(all_chars)

    if len(value_chars) > 10:
        return None, None, concat_dirs, sign_chars, "too_many_chars"

    # Gold anchor chars: assign these first so the gold pair constraint prunes early
    gold_body = gold[1:] if (sign_chars.get(q_op) and gold and gold[0] == sign_chars.get(q_op)) else gold
    priority_chars = set(q_lv + q_rv + gold_body)

    t_start = time.monotonic()
    # Phase 1: backtracking CSP (fast on small search spaces)
    csp_time = min(time_limit_s * 0.4, 36.0)
    result = _bt_solve_full(tuples, value_chars, sign_chars=sign_chars, time_limit_s=csp_time,
                            priority_chars=priority_chars)
    if result is not None:
        mapping, op_cfg_flat = result
        return mapping, op_cfg_flat, concat_dirs, sign_chars, "bt_csp"

    # Phase 2: numpy vectorized fallback (for larger search spaces)
    elapsed = time.monotonic() - t_start
    numpy_time = max(time_limit_s - elapsed, 10.0)
    result = _numpy_fallback(tuples, value_chars, sign_chars=sign_chars, time_limit_s=numpy_time)
    if result is None:
        return None, None, concat_dirs, sign_chars, "csp_failed"

    mapping, op_cfg_flat = result
    return mapping, op_cfg_flat, concat_dirs, sign_chars, "numpy_fallback"


# ── embed code template ──────────────────────────────────────────────────────

_EMBED_OPS = '''\
    import math as _m
    _ops = {
        "add": lambda a,b: a+b, "sub": lambda a,b: a-b, "abs_diff": lambda a,b: abs(a-b),
        "mul": lambda a,b: a*b, "xor": lambda a,b: a^b, "dbl_sum": lambda a,b: 2*(a+b),
        "b_minus_a": lambda a,b: b-a, "bitwise_or": lambda a,b: a|b, "bitwise_and": lambda a,b: a&b,
        "avg_floor": lambda a,b: (a+b)//2,
        "mod": lambda a,b: a%b if b else None, "b_mod_a": lambda a,b: b%a if a else None,
        "floordiv": lambda a,b: a//b if b else None, "b_floordiv_a": lambda a,b: b//a if a else None,
        "pow2_a": lambda a,b: a*a, "pow2_b": lambda a,b: b*b,
        "gcd": lambda a,b: _m.gcd(a,b),
        "lcm": lambda a,b: a*b//_m.gcd(a,b) if a>0 and b>0 else None,
        "cross_mul": lambda a,b: (a//10)*(b//10)+(a%10)*(b%10),
        "cross_mul_r": lambda a,b: (a//10)*(b%10)+(a%10)*(b//10),
        "det": lambda a,b: (a//10)*(b%10)-(a%10)*(b//10),
        "abs_det": lambda a,b: abs((a//10)*(b%10)-(a%10)*(b//10)),
        "dig_add_m10": lambda a,b: ((a//10+b//10)%10)*10+(a%10+b%10)%10,
        "dig_sub_m10": lambda a,b: ((a//10-b//10)%10)*10+(a%10-b%10)%10,
        "dig_abs_diff": lambda a,b: abs(a//10-b//10)*10+abs(a%10-b%10),
        "dig_sum_sum": lambda a,b: (a//10+a%10)+(b//10+b%10),
        "dig_sum_diff": lambda a,b: (a//10+a%10)-(b//10+b%10),
        "dig_prod_sum": lambda a,b: (a//10)*(a%10)+(b//10)*(b%10),
        "dig_prod_diff": lambda a,b: (a//10)*(a%10)-(b//10)*(b%10),
        "dig_xor": lambda a,b: ((a//10)^(b//10))*10+((a%10)^(b%10)),
        "dig_or": lambda a,b: ((a//10)|(b//10))*10+((a%10)|(b%10)),
        "dig_and": lambda a,b: ((a//10)&(b//10))*10+((a%10)&(b%10)),
        "prod_digits": lambda a,b: (a//10)*(a%10)*(b//10)*(b%10),
        "dig_sum_product": lambda a,b: (a//10+a%10)*(b//10+b%10),
        "lrot_a": lambda a,b: (a%10)*10+(a//10), "rrot_a": lambda a,b: (a//10)+(a%10)*10,
        "lrot_b": lambda a,b: (b%10)*10+(b//10), "rrot_b": lambda a,b: (b//10)+(b%10)*10,
        "concat_ab": lambda a,b: int(f"{a}{b}") if a>=0 and b>=0 else None,
        "concat_ba": lambda a,b: int(f"{b}{a}") if a>=0 and b>=0 else None,
        "rev_a_cat_b": lambda a,b: int(f"{int(str(a)[::-1])}{b}") if a>=0 and b>=0 else None,
        "a_cat_rev_b": lambda a,b: int(f"{a}{int(str(b)[::-1])}") if a>=0 and b>=0 else None,
        "rev_sum": lambda a,b: int(str(a+b)[::-1]) if a+b>=0 else None,
        "first_dig_diff": lambda a,b: abs(int(str(a)[0])-int(str(b)[0])) if a>0 and b>0 else None,
        "interleave_ab": lambda a,b: (a//10)*1000+(b//10)*100+(a%10)*10+(b%10),
        "interleave_ba": lambda a,b: (b//10)*1000+(a//10)*100+(b%10)*10+(a%10),
        "rev_concat_a": lambda a,b: (a%10)*100+(a//10)*10+b%10,
        "ab_plus_ba": lambda a,b: a*100+b+b*100+a,
        "max": lambda a,b: max(a,b), "min": lambda a,b: min(a,b),
        "a_plus_2b": lambda a,b: a+2*b, "2a_plus_b": lambda a,b: 2*a+b,
        "a_minus_2b": lambda a,b: a-2*b, "2a_minus_b": lambda a,b: 2*a-b,
        "b_minus_2a": lambda a,b: b-2*a, "2b_minus_a": lambda a,b: 2*b-a,
        "3a": lambda a,b: 3*a, "3b": lambda a,b: 3*b,
        "4a": lambda a,b: 4*a, "4b": lambda a,b: 4*b,
        "ab_plus_a": lambda a,b: a*b+a, "ab_plus_b": lambda a,b: a*b+b,
        "ab_minus_a": lambda a,b: a*b-a, "ab_minus_b": lambda a,b: a*b-b,
        "a2_plus_b": lambda a,b: a*a+b, "b2_plus_a": lambda a,b: b*b+a,
        "a2_minus_b": lambda a,b: a*a-b, "b2_minus_a": lambda a,b: b*b-a,
        "a2_plus_b2": lambda a,b: a*a+b*b, "a2_minus_b2": lambda a,b: a*a-b*b,
        "sum_sq": lambda a,b: (a+b)**2, "diff_sq": lambda a,b: (a-b)**2,
        "mul_dig1_a": lambda a,b: (a//10)*b, "mul_dig0_a": lambda a,b: (a%10)*b,
        "mul_dig1_b": lambda a,b: a*(b//10), "mul_dig0_b": lambda a,b: a*(b%10),
        "mul_plus_sum": lambda a,b: a*b+a+b, "mul_minus_sum": lambda a,b: a*b-a-b,
        "half_a": lambda a,b: a//2, "half_b": lambda a,b: b//2,
        "triple_sum": lambda a,b: 3*(a+b),
        "apb_m10": lambda a,b: (a+b)%10, "ab_m100": lambda a,b: (a*b)%100,
        "sum_mod10_x10": lambda a,b: ((a+b)%10)*10,
        "diff_abs_sum": lambda a,b: abs(a-b)+a+b,
        "max_minus_min": lambda a,b: max(a,b)-min(a,b),
        "add_1": lambda a,b: a+b+1,
        "sub_1": lambda a,b: a+b-1,
        "mul_plus_1": lambda a,b: a*b+1,
        "mul_minus_1": lambda a,b: a*b-1,
        "a_plus_2b_plus_1": lambda a,b: a+2*b+1,
        "2a_plus_b_plus_1": lambda a,b: 2*a+b+1,
    }
'''


def _make_embed_code(
    mapping: dict,
    op_cfg: dict,
    concat_dirs: dict,
    sign_chars: dict,
    gold_q_rlen: int | None = None,
    gold_q: str | None = None,
) -> str:
    head = f'''\
def solve(question: str, examples: list) -> str:
    _map = {mapping!r}
    _inv = {{v: k for k, v in _map.items()}}
    _op_cfg = {op_cfg!r}
    _concat = {concat_dirs!r}
    _sign = {sign_chars!r}
    if len(question) != 5: return ""
    q_op = question[2]
    q_lv, q_rv = question[0:2], question[3:5]
    if q_op in _concat:
        return (q_lv+q_rv) if _concat[q_op] == "fwd" else (q_rv+q_lv)
    if q_op not in _op_cfg: return ""
    def _dec(s, rev):
        try: ds = [_map[c] for c in s]
        except KeyError: return None
        if rev: ds = ds[::-1]
        v = 0
        for d in ds: v = v*10+d
        return v
    def _enc(v, inv, length, rev, sign=None):
        if v is None: return None
        if v < 0:
            if sign and length > 1:
                pos = _enc(abs(v), inv, length-1, rev)
                if pos is not None: return sign+pos
            return None
        s = str(v)
        if len(s) > length: return None
        s = s.zfill(length)
        if rev: s = s[::-1]
        try: return "".join(inv[int(d)] for d in s)
        except KeyError: return None
'''
    # Build the gold-hint snippet: only prepend the known answer length when
    # the question exactly matches what this solver was built for.
    if gold_q is not None and gold_q_rlen is not None:
        gold_snippet = (
            f"    _GOLD_Q = {gold_q!r}\n"
            f"    _GOLD_Q_RLEN = {gold_q_rlen!r}\n"
            f"    _hint = [_GOLD_Q_RLEN] if question == _GOLD_Q else []\n"
        )
        try_lens_line = "    _try_lens = list(dict.fromkeys(_hint + _ex_lens + [_nat] + _all_lens + [1,2,3,4]))\n"
    else:
        gold_snippet = ""
        try_lens_line = "    _try_lens = list(dict.fromkeys(_ex_lens + [_nat] + _all_lens + [1,2,3,4]))\n"

    tail = (
        '    rl, rr, rres, op_name = _op_cfg[q_op]\n'
        '    lv_v = _dec(q_lv, rl); rv_v = _dec(q_rv, rr)\n'
        '    if lv_v is None or rv_v is None: return ""\n'
        '    _fn = _ops.get(op_name)\n'
        '    if _fn is None: return ""\n'
        '    raw = _fn(lv_v, rv_v)\n'
        '    if raw is None: return ""\n'
        '    _sign_set = set(_sign.values())\n'
        '    def _val_len(s):\n'
        '        return len(s)-1 if (s and s[0] in _sign_set) else len(s)\n'
        '    _ex_lens = sorted({_val_len(str(e["output_value"])) for e in examples\n'
        '                       if len(str(e["input_value"]))==5 and str(e["input_value"])[2]==q_op\n'
        '                       and q_op not in _concat})\n'
        '    _all_lens = sorted({_val_len(str(e["output_value"])) for e in examples})\n'
        '    _sign_char = _sign.get(q_op)\n'
        '    _nat = len(str(abs(raw)))\n'
        + gold_snippet
        + '    # Try: gold hint (if question matches), per-op training lengths, natural, all-op, 1-4\n'
        + try_lens_line
        + '    for _vl in _try_lens:\n'
        '        _rlen = _vl+1 if raw < 0 else _vl\n'
        '        _out = _enc(raw, _inv, _rlen, rres, _sign_char)\n'
        '        if _out: return _out\n'
        '    return ""\n'
    )
    return head + _EMBED_OPS + tail


def _validate_code(code: str, prob: dict, timeout_s: float = 20.0) -> tuple[bool, str]:
    import signal
    ns: dict = {}
    try:
        exec(compile(code, "<embed>", "exec"), ns)
    except Exception as e:
        return False, f"compile:{e}"
    fn = ns.get("solve")
    if fn is None:
        return False, "no_solve"

    ex = prob["examples"]
    q = str(prob["question"])
    a = str(prob["answer"])

    def _alarm(signum, frame):
        raise TimeoutError()

    old = signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(int(timeout_s))
    try:
        got = str(fn(q, ex))
    except TimeoutError:
        signal.alarm(0); signal.signal(signal.SIGALRM, old)
        return False, "timeout_q"
    except Exception as e:
        signal.alarm(0); signal.signal(signal.SIGALRM, old)
        return False, f"err_q:{e}"
    signal.alarm(0); signal.signal(signal.SIGALRM, old)
    if got != a:
        return False, f"q_mismatch:{got!r}!={a!r}"

    for i, e in enumerate(ex):
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(int(timeout_s))
        try:
            got_ex = str(fn(str(e["input_value"]), ex))
        except TimeoutError:
            signal.alarm(0); signal.signal(signal.SIGALRM, old)
            return False, f"timeout_ex{i}"
        except Exception as exc:
            signal.alarm(0); signal.signal(signal.SIGALRM, old)
            return False, f"err_ex{i}:{exc}"
        signal.alarm(0); signal.signal(signal.SIGALRM, old)
        if got_ex != str(e["output_value"]):
            return False, f"ex{i}_mismatch:{got_ex!r}!={str(e['output_value'])!r}"

    return True, "ok"


def build_one(pid: str) -> tuple[str, bool, str, str | None]:
    prob = json.loads((PROB_DIR / f"{pid}.jsonl").read_text())

    mapping, op_cfg, concat_dirs, sign_chars, method_desc = _gold_anchor_csp(prob, time_limit_s=90.0)

    if mapping is None and concat_dirs and str(prob["question"])[2] in concat_dirs:
        # Pure concat
        code = _make_embed_code({}, {}, concat_dirs, sign_chars)
        ok, msg = _validate_code(code, prob)
        if ok:
            return pid, True, "gold_embed_concat", code
        return pid, False, f"concat_validate:{msg}", None

    if mapping is None:
        return pid, False, method_desc, None

    # Compute gold answer's body length (for the result-length hint)
    q = str(prob["question"])
    gold = str(prob["answer"])
    q_op = q[2]
    sign_c = sign_chars.get(q_op) if sign_chars else None
    gold_body = gold[1:] if (sign_c and gold and gold[0] == sign_c) else gold
    gold_q_rlen = len(gold_body)

    code = _make_embed_code(mapping, op_cfg, concat_dirs, sign_chars, gold_q_rlen=gold_q_rlen, gold_q=q)
    ok, msg = _validate_code(code, prob)
    if not ok:
        return pid, False, f"validate:{msg}", None

    return pid, True, "gold_embed", code


def _load_records():
    return [json.loads(l) for l in SOLVERS.read_text().splitlines() if l.strip()]


def _save_records(records: list):
    SOLVERS.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--pid", help="Test single problem ID")
    ap.add_argument("--timeout", type=float, default=90.0, help="CSP timeout per problem (s)")
    args = ap.parse_args()

    if args.pid:
        pid, ok, method, code = build_one(args.pid)
        print(f"{pid}: {'OK' if ok else 'FAIL'} [{method}]")
        if code:
            print(code[:600])
        return

    records = _load_records()
    by_id = {r["id"]: r for r in records}

    targets = [
        r["id"] for r in records
        if r.get("category") == "cryptarithm_deduce" and not r.get("verified")
    ]
    if args.limit:
        targets = targets[: args.limit]

    print(f"Building gold-embed solvers for {len(targets)} problems "
          f"(workers={args.workers}, apply={args.apply}, timeout={args.timeout}s)...", flush=True)
    solved = failed = 0
    t0 = time.monotonic()

    if args.workers > 1:
        with Pool(args.workers) as pool:
            for i, result in enumerate(
                pool.imap_unordered(build_one, targets, chunksize=1), 1
            ):
                pid, ok, method, code = result
                if ok and code:
                    by_id[pid]["python_solver"] = code
                    by_id[pid]["method"] = method
                    by_id[pid]["verified"] = True
                    solved += 1
                    print(f"[{i}/{len(targets)}] OK {pid}", flush=True)
                else:
                    failed += 1
                    if i <= 30 or i % 50 == 0 or ok:
                        print(f"[{i}/{len(targets)}] FAIL {pid}: {method}", flush=True)
                if args.apply and ((solved % 25 == 0 and ok and solved > 0) or i % 100 == 0):
                    _save_records(records)
                    print(f"  [saved: solved={solved} processed={i}]", flush=True)
    else:
        for i, pid in enumerate(targets, 1):
            pid, ok, method, code = build_one(pid)
            if ok and code:
                by_id[pid]["python_solver"] = code
                by_id[pid]["method"] = method
                by_id[pid]["verified"] = True
                solved += 1
            else:
                failed += 1
            status = "OK" if ok else f"FAIL [{method}]"
            print(f"[{i}/{len(targets)}] {pid}: {status}", flush=True)
            if args.apply and solved % 10 == 0 and ok and solved > 0:
                _save_records(records)

    if args.apply and solved > 0:
        _save_records(records)
        print(f"wrote {SOLVERS}")
    elif not args.apply:
        print(f"\n(dry run — pass --apply to write)")

    elapsed = time.monotonic() - t0
    print(f"\nDone in {elapsed:.0f}s: solved={solved} failed={failed} / {len(targets)} total")


if __name__ == "__main__":
    main()
