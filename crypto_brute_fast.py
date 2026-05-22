#!/usr/bin/env python3
"""
crypto_brute_fast.py — NumPy-vectorized brute-force independent solver.

Tests all P(10,k) bijection permutations simultaneously using numpy.
For k=10 chars: 3.6M bijections tested in ~5-15 seconds per operator.

Usage:
    python3 crypto_brute_fast.py [problem_id_or_index] [--all] [--limit N]
"""
import json, math, itertools, os, sys, time, argparse
from pathlib import Path
import numpy as np
from collections import Counter

sys.path.insert(0, '/home/kd/Desktop/proj/kaggle/nemotron')
os.chdir('/home/kd/Desktop/proj/kaggle/nemotron')

from nemotron_data.solvers.cryptarithm import (
    _CRYPTO_OPS, _TRANSFORMS,
    _build_entries, _run_merge,
)

# ─── Extended operation kernels (fast numpy scalar ops) ─────────────────────
# Each op takes (lv, rv) as numpy int arrays and returns result array (or None).
# Values outside [0,9999] or None indicate invalid.

def _np_ops():
    """Return list of (name, fn) where fn(lv, rv) → numpy array."""
    import math as _m
    ops = []
    # Existing 37
    ops += [
        ('add',         lambda a,b: a+b),
        ('sub',         lambda a,b: a-b),
        ('abs_diff',    lambda a,b: np.abs(a-b)),
        ('mul',         lambda a,b: a*b),
        ('xor',         lambda a,b: a^b),
        ('dbl_sum',     lambda a,b: 2*(a+b)),
        ('b_minus_a',   lambda a,b: b-a),
        ('bitwise_or',  lambda a,b: a|b),
        ('bitwise_and', lambda a,b: a&b),
        ('avg_floor',   lambda a,b: (a+b)//2),
        ('mod',         lambda a,b: np.where(b!=0, a%np.where(b!=0,b,1), -1)),
        ('b_mod_a',     lambda a,b: np.where(a!=0, b%np.where(a!=0,a,1), -1)),
        ('floordiv',    lambda a,b: np.where(b!=0, a//np.where(b!=0,b,1), -1)),
        ('b_floordiv_a',lambda a,b: np.where(a!=0, b//np.where(a!=0,a,1), -1)),
        ('pow2_a',      lambda a,b: a*a),
        ('pow2_b',      lambda a,b: b*b),
        ('cross_mul',   lambda a,b: (a//10)*(b//10)+(a%10)*(b%10)),
        ('cross_mul_r', lambda a,b: (a//10)*(b%10)+(a%10)*(b//10)),
        ('det',         lambda a,b: (a//10)*(b%10)-(a%10)*(b//10)),
        ('abs_det',     lambda a,b: np.abs((a//10)*(b%10)-(a%10)*(b//10))),
        ('dig_add_m10', lambda a,b: ((a//10+b//10)%10)*10+(a%10+b%10)%10),
        ('dig_sub_m10', lambda a,b: ((a//10-b//10)%10)*10+(a%10-b%10)%10),
        ('dig_abs_diff',lambda a,b: np.abs(a//10-b//10)*10+np.abs(a%10-b%10)),
        ('dig_sum_sum', lambda a,b: (a//10+a%10)+(b//10+b%10)),
        ('dig_sum_diff',lambda a,b: (a//10+a%10)-(b//10+b%10)),
        ('dig_prod_sum',lambda a,b: (a//10)*(a%10)+(b//10)*(b%10)),
        ('dig_prod_diff',lambda a,b:(a//10)*(a%10)-(b//10)*(b%10)),
        ('dig_xor',     lambda a,b: (a//10^b//10)*10+(a%10^b%10)),
        ('dig_or',      lambda a,b: (a//10|b//10)*10+(a%10|b%10)),
        ('dig_and',     lambda a,b: (a//10&b//10)*10+(a%10&b%10)),
        ('prod_digits', lambda a,b: (a//10)*(a%10)*(b//10)*(b%10)),
        ('gcd',         lambda a,b: np.gcd(a,b)),
    ]
    # New ops
    ops += [
        ('max',         lambda a,b: np.maximum(a,b)),
        ('min',         lambda a,b: np.minimum(a,b)),
        ('a_plus_2b',   lambda a,b: a+2*b),
        ('2a_plus_b',   lambda a,b: 2*a+b),
        ('a_minus_2b',  lambda a,b: a-2*b),
        ('2a_minus_b',  lambda a,b: 2*a-b),
        ('b_minus_2a',  lambda a,b: b-2*a),
        ('2b_minus_a',  lambda a,b: 2*b-a),
        ('3a',          lambda a,b: 3*a),
        ('3b',          lambda a,b: 3*b),
        ('4a',          lambda a,b: 4*a),
        ('4b',          lambda a,b: 4*b),
        ('ab_plus_a',   lambda a,b: a*b+a),
        ('ab_plus_b',   lambda a,b: a*b+b),
        ('ab_minus_a',  lambda a,b: a*b-a),
        ('ab_minus_b',  lambda a,b: a*b-b),
        ('a2_plus_b',   lambda a,b: a*a+b),
        ('b2_plus_a',   lambda a,b: b*b+a),
        ('a2_minus_b',  lambda a,b: a*a-b),
        ('b2_minus_a',  lambda a,b: b*b-a),
        ('a2_plus_b2',  lambda a,b: a*a+b*b),
        ('a2_minus_b2', lambda a,b: a*a-b*b),
        ('sum_sq',      lambda a,b: (a+b)**2),
        ('diff_sq',     lambda a,b: (a-b)**2),
        ('interleave_ab',lambda a,b: (a//10)*1000+(b//10)*100+(a%10)*10+(b%10)),
        ('interleave_ba',lambda a,b: (b//10)*1000+(a//10)*100+(b%10)*10+(a%10)),
        ('mul_dig1_a',  lambda a,b: (a//10)*b),
        ('mul_dig0_a',  lambda a,b: (a%10)*b),
        ('mul_dig1_b',  lambda a,b: a*(b//10)),
        ('mul_dig0_b',  lambda a,b: a*(b%10)),
        ('dig_sum_product',lambda a,b:(a//10+a%10)*(b//10+b%10)),
        ('lrot_a',      lambda a,b: (a%10)*10+(a//10)),
        ('rrot_a',      lambda a,b: (a//10)+(a%10)*10),
        ('lrot_b',      lambda a,b: (b%10)*10+(b//10)),
        ('rrot_b',      lambda a,b: (b//10)+(b%10)*10),
        ('mul_plus_sum',lambda a,b: a*b+a+b),
        ('mul_minus_sum',lambda a,b: a*b-a-b),
        ('half_a',      lambda a,b: a//2),
        ('half_b',      lambda a,b: b//2),
        ('triple_sum',  lambda a,b: 3*(a+b)),
        ('apb_m10',     lambda a,b: (a+b)%10),
        ('ab_m100',     lambda a,b: (a*b)%100),
        # concat operations (only when both are reasonable)
        ('concat_ab',   lambda a,b: a*100+b),   # simplified for 2-digit operands
        ('concat_ba',   lambda a,b: b*100+a),
        # Rev concat (treat as interleave with tens/units swapped)
        ('rev_concat_a',lambda a,b: (a%10)*100+(a//10)*10+b%10),
        # NOTE: rev_a_cat_b and a_cat_rev_b are 4-digit ops — added dynamically
        # by find_per_op_solutions only when max training result length >= 4.
        # Including them in NP_OPS here changes which bijections are found within the
        # timeout window even when filtered out, causing non-deterministic regressions.
        # Ops present in CSP solver but missing here
        # rev_sum: reverse digits of (a+b); vectorized for sum 0-198 (3 digits max)
        ('rev_sum',      lambda a,b: (lambda s:
                             np.where(s>=100, (s%10)*100+((s//10)%10)*10+(s//100),
                             np.where(s>=10,  (s%10)*10+(s//10), s)))(a+b)),
        # first_dig_diff: |first_digit(a) - first_digit(b)| for 2-digit inputs
        ('first_dig_diff',lambda a,b: np.where((a>0)&(b>0),
                              np.abs(np.where(a>=10,a//10,a) - np.where(b>=10,b//10,b)), -1)),
        # More combinatorial ops
        ('ab_plus_ba',   lambda a,b: a*100+b + b*100+a),
        ('lcm',          lambda a,b: np.where((a>0)&(b>0), a*b//np.gcd(a,b), -1)),
        ('sum_mod10_x10',lambda a,b: ((a+b)%10)*10),   # tens digit of sum * 10
        ('diff_abs_sum', lambda a,b: np.abs(a-b)+a+b),
        ('max_minus_min',lambda a,b: np.maximum(a,b)-np.minimum(a,b)),
    ]
    return ops

NP_OPS = _np_ops()

# Extended ops list for problems with 4+ char training results.
# rev_a_cat_b/a_cat_rev_b are only valid for 4-digit results; including them
# in NP_OPS for short-result problems shifts which bijections are found within
# the timeout window, causing non-deterministic regressions.
_NP_OPS_LONG = NP_OPS + [
    ('rev_a_cat_b', lambda a,b: (a%10)*1000+(a//10)*100+(b//10)*10+(b%10)),
    ('a_cat_rev_b', lambda a,b: (a//10)*1000+(a%10)*100+(b%10)*10+(b//10)),
]

# Ops that only make sense when training results are at least this many chars long.
# rev_a_cat_b / a_cat_rev_b are 4-digit ops; allowing them for 3-char results
# creates spurious bijections (leading digit is 0 → 3-char encoding).
_OP_MIN_RLEN: dict[str, int] = {
    'rev_a_cat_b': 4,
    'a_cat_rev_b': 4,
}


# ─── Permutation generation ──────────────────────────────────────────────────

def gen_perms_np(k):
    """Generate all P(10,k) permutations as numpy array (N, k)."""
    perms = list(itertools.permutations(range(10), k))
    return np.array(perms, dtype=np.int32)


# ─── Vectorized consistency check ────────────────────────────────────────────

def check_op_vectorized(perms_np, chars_list, lv_chars, rv_chars, res_chars,
                         rl, rr, rres, op_fn, zero_pad=True):
    """
    For each permutation in perms_np, check if op_fn(LV_num, RV_num) encodes
    to res_chars (with optional zero-padding for leading-zero results).

    perms_np: shape (N, k), perms_np[i,j] = digit assigned to chars_list[j]
    Returns boolean mask of shape (N,).
    """
    char_to_idx = {c: i for i, c in enumerate(chars_list)}
    n = len(perms_np)

    def get_digits(char_seq):
        return perms_np[:, [char_to_idx[c] for c in char_seq]]

    # Decode LV and RV
    lv_digits = get_digits(lv_chars)   # (N, 2)
    rv_digits = get_digits(rv_chars)   # (N, 2)
    if rl: lv_digits = lv_digits[:, ::-1]
    if rr: rv_digits = rv_digits[:, ::-1]

    lv_num = lv_digits[:, 0] * 10 + lv_digits[:, 1]
    rv_num = rv_digits[:, 0] * 10 + rv_digits[:, 1]

    # Compute operation result
    try:
        raw = op_fn(lv_num.astype(np.int64), rv_num.astype(np.int64))
    except Exception:
        return np.zeros(n, dtype=bool)

    raw = np.asarray(raw, dtype=np.int64)

    # Get expected result digits
    res_digits = get_digits(res_chars)   # (N, rlen)
    rlen = len(res_chars)

    # Compute expected result value from bijection
    # expected_val = sum(res_digits[:, i] * 10^(rlen-1-i) for i in range(rlen))
    powers = np.array([10**(rlen-1-i) for i in range(rlen)], dtype=np.int64)
    if rres:
        powers = powers[::-1]  # reversed result encoding
    expected_val = (res_digits * powers).sum(axis=1)

    if zero_pad:
        # With zero-padding: raw can be smaller (leading zeros in result)
        max_raw = 10**rlen - 1
        valid = (raw >= 0) & (raw <= max_raw)
        return valid & (raw == expected_val)
    else:
        return raw == expected_val


# ─── Per-operator solver (much faster than global) ───────────────────────────

MAX_PER_OP_SOLUTIONS = 5000  # cap solutions per operator to bound cross-merge
_OP_SEARCH_TIMEOUT = 8.0    # seconds per operator unconstrained search

def _op_body(res_str, sign_char):
    """Strip sign prefix from result string."""
    if sign_char and res_str and res_str[0] == sign_char:
        return res_str[1:]
    return res_str


def gen_perms_filtered_np(chars, fixed_bij):
    """
    Generate only permutations of chars consistent with fixed_bij.
    Huge speedup when many chars are already fixed.
    Returns numpy array (N, k) or empty array.
    """
    k = len(chars)
    char_to_idx = {c: i for i, c in enumerate(chars)}

    fixed_in_op = {}   # char→digit for chars IN this op that are already fixed
    fixed_digits = set(fixed_bij.values())  # ALL digits used globally

    for c, d in fixed_bij.items():
        if c in char_to_idx:
            fixed_in_op[c] = d

    free_chars = [c for c in chars if c not in fixed_in_op]
    # Free chars cannot use ANY digit already assigned globally
    free_digits = [d for d in range(10) if d not in fixed_digits]

    if len(free_chars) > len(free_digits):
        return np.empty((0, k), dtype=np.int32)

    if not free_chars:
        # All chars fixed — single permutation
        perm = [fixed_in_op[c] for c in chars]
        return np.array([perm], dtype=np.int32)

    free_perms = np.array(list(itertools.permutations(free_digits, len(free_chars))),
                          dtype=np.int32)
    N = len(free_perms)

    full = np.zeros((N, k), dtype=np.int32)
    free_idx = 0
    for i, c in enumerate(chars):
        if c in fixed_in_op:
            full[:, i] = fixed_in_op[c]
        else:
            full[:, i] = free_perms[:, free_idx]
            free_idx += 1

    return full


def _precompute_pair_data(perms, chars, pairs, sign_char, rl, rr, rres):
    """
    Pre-compute (lv_num, rv_num, expected_val, max_val) for all pairs under a given transform.
    Moves expensive fancy indexing outside the op inner loop.
    """
    c2i = {c: i for i, c in enumerate(chars)}
    N = len(perms)
    result = []
    for lv_str, rv_str, res_str in pairs:
        body = _op_body(res_str, sign_char)

        lv_idx = [c2i[c] for c in lv_str]
        rv_idx = [c2i[c] for c in rv_str]
        res_idx = [c2i[c] for c in body]

        lv_d = perms[:, lv_idx]
        if rl: lv_d = lv_d[:, ::-1]
        rv_d = perms[:, rv_idx]
        if rr: rv_d = rv_d[:, ::-1]

        lv_num = (lv_d[:, 0] * 10 + lv_d[:, 1]).astype(np.int64)
        rv_num = (rv_d[:, 0] * 10 + rv_d[:, 1]).astype(np.int64)

        rlen = len(body)
        powers = np.array([10**(rlen-1-i) for i in range(rlen)], dtype=np.int64)
        if rres: powers = powers[::-1]
        res_d = perms[:, res_idx].astype(np.int64)
        expected_val = (res_d * powers).sum(axis=1)
        max_val = 10**rlen - 1

        # If sign char is present and this result is prefixed by it → raw is NEGATIVE
        if sign_char and res_str.startswith(sign_char):
            expected_val = -expected_val  # op must return negative value

        result.append((lv_num, rv_num, expected_val, max_val))
    return result


def find_per_op_solutions(pairs, sign_char, fixed_bij=None, verbose=False):
    """
    For one arithmetic operator, enumerate all (partial_bijection, transform, op_name)
    consistent with ALL training pairs.

    fixed_bij: if provided, restrict permutation space to only compatible bijections
               (huge speedup for subsequent operators after seed is fixed).
    Returns list of (bij_dict, (rl,rr,rres), op_name).
    """
    chars_in_op = set()
    for lv, rv, res in pairs:
        body = _op_body(res, sign_char)
        chars_in_op.update(lv + rv + body)
    chars = sorted(chars_in_op)
    k = len(chars)

    if fixed_bij:
        perms = gen_perms_filtered_np(chars, fixed_bij)
    else:
        perms = gen_perms_np(k)

    N = len(perms)
    if N == 0:
        return []

    if verbose:
        print(f"    k={k}, {N:,} perms to check")

    # Compute max result length from training pairs (used to filter min-rlen ops)
    max_rlen_training = max(
        (len(_op_body(res, sign_char)) for _, _, res in pairs),
        default=0
    )

    # Use NP_OPS, optionally extended with 4-digit-only ops for long results.
    # _NP_OPS_LONG is defined at module level to avoid per-call overhead.
    effective_ops = _NP_OPS_LONG if max_rlen_training >= 4 else NP_OPS

    results = []
    t_start = time.monotonic()

    for (rl, rr, rres) in _TRANSFORMS:
        if time.monotonic() - t_start > _OP_SEARCH_TIMEOUT:
            break  # timeout — return partial results
        # Pre-compute pair data once per transform (expensive fancy indexing)
        pair_data = _precompute_pair_data(perms, chars, pairs, sign_char, rl, rr, rres)

        for op_name, op_fn in effective_ops:
            if time.monotonic() - t_start > _OP_SEARCH_TIMEOUT:
                break  # timeout
            mask = np.ones(N, dtype=bool)
            for (lv_num, rv_num, expected_val, max_val) in pair_data:
                try:
                    raw = op_fn(lv_num, rv_num)
                except Exception:
                    mask[:] = False
                    break
                raw = np.asarray(raw, dtype=np.int64)
                # expected_val is negative if the training result has sign prefix
                # For negative expected: op must return negative value equal to expected
                # For positive expected: op must return non-negative value equal to expected
                ev = expected_val   # shape (N,)
                neg_mask = (ev < 0)
                if neg_mask.any():
                    # Mixed or all-negative: handle per-element
                    ok = np.where(neg_mask,
                                  (raw < 0) & (raw == ev),
                                  (raw >= 0) & (raw <= max_val) & (raw == ev))
                else:
                    ok = (raw >= 0) & (raw <= max_val) & (raw == ev)
                mask &= ok
                if not mask.any():
                    break
            if mask.any():
                valid = perms[mask]
                for perm in valid:
                    results.append((dict(zip(chars, perm.tolist())), (rl, rr, rres), op_name))
                    if len(results) >= MAX_PER_OP_SOLUTIONS:
                        return results

    return results


def _bij_compatible(bij1, bij2):
    """Check if two partial bijections are compatible."""
    for c, d in bij2.items():
        if c in bij1:
            if bij1[c] != d:
                return False
        else:
            if d in bij1.values():
                return False
    return True


def _bij_merge(bij1, bij2):
    """Merge two compatible partial bijections."""
    merged = dict(bij1)
    for c, d in bij2.items():
        if c not in merged:
            merged[c] = d
    return merged


def apply_cfg_to_question(q_lv, q_rv, q_op, bij, cfg, sign_chars, NP_OPS_dict,
                          arith_by_op=None, all_chars=None):
    """Apply discovered bijection + op config to compute the answer string.

    Handles mystery chars in both operands (q_lv/q_rv) and the result.
    Returns (answer_str, mystery_score):
      score 0 = no mystery chars needed
      score 1 = q_op is a mystery char (operator char itself needed in result)
      score 2 = other mystery chars needed
      score 99 = failed
    """
    import itertools as _it

    if q_op not in cfg:
        return None, 99
    transform, op_name = cfg[q_op]
    rl, rr, rres = transform
    op_fn = NP_OPS_dict[op_name]
    sign = sign_chars.get(q_op)

    # Collect ALL observed result lengths for the question op (more robust than just first).
    # These lengths are tried first in decode to handle leading-zero encodings correctly.
    # Expected result length from training data (most reliable)
    expected_rlen = None
    if arith_by_op and q_op in arith_by_op:
        sign_c = sign_chars.get(q_op)
        for _lv, _rv, res in arith_by_op[q_op]:
            body = _op_body(res, sign_c)
            expected_rlen = len(body)
            break

    def _rlens(raw_abs, mystery=False):
        """Return rlen candidates.

        Strict decode (mystery=False): tries natural length first so that answers
        without leading zeros are preferred (e.g. 3-char answer when training showed
        4-char results, as in '0454705a').

        Mystery output decode (mystery=True): tries expected_rlen first to avoid
        spurious 1-char mystery answers when the correct answer is multi-char.
        """
        nat = len(str(raw_abs))
        if mystery and expected_rlen is not None:
            # Prefer expected_rlen for mystery decode; also include natural and longer
            r = [expected_rlen]
            if nat not in r:
                r.append(nat)
        else:
            # Natural first for strict decode
            r = [nat]
            if expected_rlen is not None and expected_rlen not in r:
                r.append(expected_rlen)
        for x in range(nat + 1, 5):
            if x not in r:
                r.append(x)
        return r

    def _decode_raw(raw_abs, prefix, inv, mystery=False):
        """Decode raw_abs to answer string using digit→char map inv. Returns str or None."""
        for rlen in _rlens(raw_abs, mystery=mystery):
            raw_s = str(raw_abs)
            if len(raw_s) > rlen:
                continue
            raw_s = raw_s.zfill(rlen)
            if rres:
                raw_s = raw_s[::-1]
            try:
                return prefix + ''.join(inv[int(d)] for d in raw_s)
            except KeyError:
                continue
        return None

    bij_inv = {v: k for k, v in bij.items()}

    def _compute_and_decode(ext_bij):
        """Eval op + decode result with extended bijection. Returns (ans, score) or (None,99)."""
        try:
            lv_d = [ext_bij[c] for c in q_lv]
            rv_d = [ext_bij[c] for c in q_rv]
        except KeyError:
            return None, 99
        if rl: lv_d = lv_d[::-1]
        if rr: rv_d = rv_d[::-1]
        lv_num = lv_d[0]*10 + lv_d[1]
        rv_num = rv_d[0]*10 + rv_d[1]
        try:
            raw = int(op_fn(np.array([lv_num], dtype=np.int64),
                            np.array([rv_num], dtype=np.int64))[0])
        except Exception:
            return None, 99
        if raw < 0:
            if sign is None:
                return None, 99
            raw_abs, prefix = abs(raw), sign
        else:
            raw_abs, prefix = raw, ''

        ext_inv = {v: k for k, v in ext_bij.items()}
        # Compute mystery chars added beyond the original bij
        extra_chars = set(ext_bij.keys()) - set(bij.keys())

        # Try strict decode (no further mystery extensions)
        ans = _decode_raw(raw_abs, prefix, ext_inv)
        if ans is not None:
            score = 0 if not extra_chars else (1 if q_op in extra_chars else 2)
            return ans, score

        # Try mystery output char assignments: assign free digits → remaining mystery chars
        out_mystery = [c for c in (all_chars or set()) if c not in ext_bij]
        ext_free = sorted(d for d in range(10) if d not in ext_inv)
        if not out_mystery or not ext_free:
            return None, 99

        # Priority: q_op first, then sorted
        priority = [q_op] + [c for c in sorted(out_mystery) if c != q_op]
        myst = [c for c in priority if c in out_mystery]

        # Enumerate: choose min(|myst|, |free|) mystery chars and assign to free digit perms
        n = min(len(myst), len(ext_free))
        for char_sub in _it.combinations(myst, n):
            for dig_perm in _it.permutations(ext_free, n):
                ext_inv2 = dict(ext_inv)
                ext_inv2.update(zip(dig_perm, char_sub))
                ans = _decode_raw(raw_abs, prefix, ext_inv2, mystery=True)
                if ans is not None:
                    all_extra = extra_chars | set(char_sub)
                    score = 1 if q_op in all_extra else 2
                    return ans, score
        return None, 99

    # Detect mystery chars in operands (not in bij at all)
    op_mystery = sorted(set(c for c in q_lv + q_rv if c not in bij))

    # Case 1: No mystery in operands — direct computation
    if not op_mystery:
        return _compute_and_decode(bij)

    # Case 2: Mystery chars in operands — enumerate all digit assignments for them
    free_digits = sorted(d for d in range(10) if d not in bij_inv)
    if len(op_mystery) > len(free_digits):
        return None, 99

    best = (None, 99)
    for perm in _it.permutations(free_digits, len(op_mystery)):
        ext_bij = dict(bij)
        ext_bij.update(zip(op_mystery, perm))
        ans, score = _compute_and_decode(ext_bij)
        if ans is not None and score < best[1]:
            best = (ans, score)
            if score == 0:
                return best  # perfect score, stop early
    return best


def solve_problem_fast(p, verbose=False):
    """
    Per-operator brute-force with cascaded constraint propagation.

    Strategy:
      1. For each operator, estimate solution count (unconstrained per-op search)
      2. Pick the most constrained operator as seed
      3. For each seed solution, run CONSTRAINED searches for remaining ops
         (constrained = only perms compatible with already-fixed chars/digits)
      4. Cross-merge to find globally consistent (bijection, cfg)

    Returns (answer, bijection_dict, cfg_dict) or (None, None, None).
    """
    examples = p['examples']
    question = str(p['question'])
    NP_OPS_dict = dict(NP_OPS)

    # Parse training examples
    by_op = {}
    for e in examples:
        iv, ov = str(e['input_value']), str(e['output_value'])
        if len(iv) == 5:
            by_op.setdefault(iv[2], []).append((iv[0:2], iv[3:5], ov))

    # Concat detection
    concat_dirs = {}
    for op, pairs in by_op.items():
        if all(ov == lv+rv for lv, rv, ov in pairs):
            concat_dirs[op] = 'fwd'
        elif all(ov == rv+lv and lv != rv for lv, rv, ov in pairs):
            concat_dirs[op] = 'rev'

    q_lv, q_op, q_rv = question[0:2], question[2], question[3:5]
    if q_op in concat_dirs:
        return (q_lv+q_rv) if concat_dirs[q_op]=='fwd' else (q_rv+q_lv), {}, {}

    arith_by_op = {op: ps for op, ps in by_op.items() if op not in concat_dirs}

    # Sign detection
    operand_chars_set = set()
    for op, pairs in arith_by_op.items():
        for lv, rv, _ in pairs:
            operand_chars_set.update(lv + rv)
    sign_chars = {}
    for op, pairs in arith_by_op.items():
        for lv, rv, res in pairs:
            if res and res[0] == op and op not in operand_chars_set:
                sign_chars[op] = op
    # Fallback sign: even if no training result starts with op, the question can still
    # give a negative result if the op doesn't appear in any operand.
    # Allow using op as sign prefix so apply_cfg_to_question can encode raw < 0.
    for op in arith_by_op:
        if op not in sign_chars and op not in operand_chars_set:
            sign_chars[op] = op

    q_chars = set(q_lv + q_rv)

    # Build full alphabet: ALL chars seen across training + question (including operator chars)
    # Operator chars are part of the 10-char alphabet and may appear in answers
    all_chars = set(q_lv + q_rv + q_op)  # include question operator char too
    for e in examples:
        iv, ov = str(e['input_value']), str(e['output_value'])
        all_chars.update(iv)   # includes the operator at position 2
        all_chars.update(ov)   # result chars

    if verbose:
        print(f"  arith_ops={list(arith_by_op.keys())}, q_op='{q_op}', q_chars={q_chars}")

    ops = list(arith_by_op.keys())

    # Step 1: Run unconstrained per-op search for ALL operators.
    # This gives us solutions AND helps identify the most-constrained (fewest solutions) op.
    op_solutions = {}  # op → list of (bij_dict, transform, op_name)
    op_k = {}          # op → number of distinct chars (= search difficulty)
    op_timed_out = {}  # op → bool (hit MAX_PER_OP_SOLUTIONS cap)
    for op in ops:
        pairs = arith_by_op[op]
        sign = sign_chars.get(op)
        k = len(set().union(*[set(lv+rv+_op_body(r,sign)) for lv,rv,r in pairs]))
        op_k[op] = k
        t0 = time.monotonic()
        sols = find_per_op_solutions(pairs, sign, fixed_bij=None, verbose=False)
        elapsed_op = time.monotonic() - t0
        op_solutions[op] = sols
        # Mark as timed-out if: hit solution cap OR time budget nearly exhausted.
        # Time-timed-out ops have INCOMPLETE solution sets and should NOT be used as seeds.
        op_timed_out[op] = (len(sols) >= MAX_PER_OP_SOLUTIONS or
                            elapsed_op >= _OP_SEARCH_TIMEOUT * 0.85)
        if verbose:
            print(f"    op='{op}': {len(sols)} solutions in {time.monotonic()-t0:.2f}s (k={k})"
                  f"{'[CAPPED]' if op_timed_out[op] else ''}")
        if not sols and len(pairs) > 0:
            if op_timed_out[op]:
                # Timed out with 0 solutions found — search was incomplete.
                # Don't exit; this op will be skipped in the cascade.
                if verbose:
                    print(f"  op='{op}' timed out with 0 solutions — will skip its constraint")
            else:
                # Genuine 0 solutions (search completed): exotic op not in NP_OPS.
                # Don't exit; skip this op so we can still answer using other ops.
                if verbose:
                    print(f"  op='{op}' has NO solutions (exotic op) — skipping constraint")

    # Step 2: Sort operators for seeding.
    # Non-timed-out ops go first (complete solution sets, most constrained = fewest solutions).
    # Timed-out ops go last; among them, prefer MORE solutions (better coverage for seed).
    def _op_sort_key(op):
        to = op_timed_out[op]
        n = len(op_solutions[op])
        if not to:
            return (0, n)     # non-timed-out: fewer solutions = more constrained = better seed
        else:
            return (1, -n)    # timed-out: more solutions = more diverse = better seed

    ops_sorted = sorted(ops, key=_op_sort_key)

    if verbose:
        for op in ops_sorted:
            print(f"    sorted op='{op}': {len(op_solutions[op])} solutions")

    # Step 3: Generator-based constrained search — yields ALL valid (bij, cfg) pairs
    # For each candidate, try to produce a valid answer before committing.
    def gen_solutions(op_idx, current_bij, current_cfg):
        if op_idx == len(ops_sorted):
            # Yield all complete bijections; apply_cfg_to_question handles any
            # mystery chars still missing from q_lv/q_rv via digit enumeration.
            yield current_bij, current_cfg
            return

        op = ops_sorted[op_idx]
        pairs = arith_by_op[op]
        sign = sign_chars.get(op)

        if op_idx == 0:
            candidates = op_solutions[op]
        else:
            candidates = find_per_op_solutions(pairs, sign, fixed_bij=current_bij, verbose=False)

        if not candidates:
            if not op_solutions[op]:
                # Exotic op: unconstrained search also found 0 solutions — no NP_OP
                # formula fits this operator. Skip its constraint entirely.
                yield from gen_solutions(op_idx + 1, current_bij, current_cfg)
            # else: constrained search found 0 — current bijection is incompatible
            # with this op's training examples. Discard this branch.
            return

        for (partial_bij, transform, op_name) in candidates:
            if time.monotonic() - t0 > MAX_CASCADE_TIME:
                return  # global cascade timeout — stop generating
            if _bij_compatible(current_bij, partial_bij):
                merged = _bij_merge(current_bij, partial_bij)
                yield from gen_solutions(op_idx + 1, merged,
                                         {**current_cfg, op: (transform, op_name)})

    if verbose:
        print(f"  Starting constrained search ...")
    t0 = time.monotonic()

    MAX_CANDIDATES = 500  # collect this many bijection solutions for voting
    MAX_CASCADE_TIME = 25.0  # total seconds for cascade search (prevents 200s+ hangs)

    # Collect (ans, score, bij, cfg) for all candidates
    candidates_found = []
    ans_votes: Counter = Counter()
    for cand_no, (bij, cfg) in enumerate(gen_solutions(0, {}, {})):
        if cand_no >= MAX_CANDIDATES:
            break
        if time.monotonic() - t0 > MAX_CASCADE_TIME:
            break
        ans, score = apply_cfg_to_question(q_lv, q_rv, q_op, bij, cfg, sign_chars, NP_OPS_dict,
                                           arith_by_op=arith_by_op, all_chars=all_chars)
        if ans is not None:
            candidates_found.append((score, ans, bij, cfg))
            ans_votes[ans] += 1
            # If we have a perfect score=0 answer AND enough candidates to be confident, stop early
            if score == 0 and cand_no >= 30:
                break

    if verbose:
        elapsed = time.monotonic() - t0
        n = len(candidates_found)
        print(f"  Search done in {elapsed:.2f}s: {n} candidate answers found")

    if not candidates_found:
        return None, None, None

    # Sign-consistency heuristic: if ALL training results for q_op show sign prefix,
    # then unsigned results for the question are unlikely correct — downgrade their score.
    # (Safe: only affects score=0 no-mystery candidates; existing-solver handles already-
    #  correct problems so brute force is never called for them.)
    q_sign_char = sign_chars.get(q_op)
    all_training_signed = False
    if q_sign_char and q_op in arith_by_op:
        q_pairs = arith_by_op[q_op]
        all_training_signed = (len(q_pairs) > 0 and
                               all(res and res[0] == q_sign_char for _, _, res in q_pairs))

    if all_training_signed:
        # Downgrade score=0 unsigned answers to score=1 (they have no mystery chars but
        # violate the sign pattern observed in training).
        candidates_found = [
            (score if (ans.startswith(q_sign_char) or score != 0) else 1,
             ans, bij, cfg)
            for score, ans, bij, cfg in candidates_found
        ]

    # Prefer candidates whose q_op formula is in the known dataset formula set.
    # Exotic NP_OPS formulas match by coincidence on sparse training; known ones
    # are the actual dataset operations. Filter to known-formula candidates when any exist.
    _KNOWN_FORMULA_NAMES = frozenset(name for name, _ in _CRYPTO_OPS)
    # Require ALL ops (not just q_op) to use known formulas — the dataset only uses
    # the 37 operations in _CRYPTO_OPS. Exotic NP_OP matches are coincidental.
    known_cands = [c for c in candidates_found
                   if all(v[1] in _KNOWN_FORMULA_NAMES for v in c[3].values())]
    if known_cands:
        candidates_found = known_cands

    # Score 0: no mystery (best), 1: q_op mystery, 2: other mystery
    # Strategy: vote by answer string, weighted by inverse score
    ans_scores = {}  # ans → best_score seen
    ans_bij = {}     # ans → (bij, cfg) from best scoring candidate
    ans_votes = Counter()

    for score, ans, bij, cfg in candidates_found:
        ans_votes[ans] += 1
        if ans not in ans_scores or score < ans_scores[ans]:
            ans_scores[ans] = score
            ans_bij[ans] = (bij, cfg)

    # Pick answer by: lowest score first, then most votes
    best_ans = min(ans_scores, key=lambda a: (ans_scores[a], -ans_votes[a]))
    best_bij, best_cfg = ans_bij[best_ans]

    if verbose:
        top = ans_votes.most_common(5)
        print(f"  Vote results: {top}")
        print(f"  Answer: {repr(best_ans)} (score={ans_scores[best_ans]}, votes={ans_votes[best_ans]})")

    return best_ans, best_bij, best_cfg


# ─── Load problems ────────────────────────────────────────────────────────────

def load_problems(limit=None):
    problems = []
    for fname in sorted(os.listdir('dataset/problems')):
        if not fname.endswith('.jsonl'):
            continue
        with open(f'dataset/problems/{fname}') as f:
            d = json.load(f)
        if d.get('category') == 'cryptarithm_deduce':
            problems.append(d)
            if limit and len(problems) >= limit:
                break
    return problems


def try_existing(p):
    try:
        from nemotron_data.solvers.cryptarithm_deduce_csp import solve
        return solve(p['question'], p['examples'])
    except Exception:
        return ''


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pid', nargs='?', help='Problem ID or index to test')
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--limit', type=int, default=200)
    ap.add_argument('--output', default='/tmp/crypto_fast_solutions.jsonl')
    args = ap.parse_args()

    problems = load_problems(limit=args.limit)

    if args.pid and not args.all:
        # Test single problem
        try:
            idx = int(args.pid)
            p = problems[idx]
        except (ValueError, IndexError):
            p = next((x for x in problems if x['id'] == args.pid), None)
            if p is None:
                print(f"Problem {args.pid!r} not found")
                return
        print(f"Problem: {p['id']} | Question: {p['question']} | Expected: {p['answer']}")
        t0 = time.monotonic()
        ans, bij, cfg = solve_problem_fast(p, verbose=True)
        print(f"Time: {time.monotonic()-t0:.2f}s")
        print(f"Answer: {repr(ans)} | Correct: {ans==p['answer']}")
        if bij:
            print(f"Bijection: {bij}")
            print(f"Op config: {cfg}")
        return

    # Run on all problems
    print(f"Running on {len(problems)} problems...")
    correct = wrong = empty = 0
    new_ops = Counter()
    known_ops = {name for name, _ in _CRYPTO_OPS}

    with open(args.output, 'w') as out:
        for i, p in enumerate(problems):
            existing = try_existing(p)
            answer = str(p['answer'])

            if existing == answer:
                correct += 1
                rec = {'id': p['id'], 'got': existing, 'correct': True, 'method': 'existing'}
            else:
                t0 = time.monotonic()
                ans, bij, cfg = solve_problem_fast(p, verbose=False)
                elapsed = time.monotonic()-t0

                if ans == answer:
                    correct += 1
                    method = 'brute'
                    # Check for new ops
                    for op_ch, (rl,rr,rres,op_name) in (cfg or {}).items():
                        if op_name not in known_ops:
                            new_ops[op_name] += 1
                    status = '✓'
                elif ans is None:
                    empty += 1
                    method = 'none'
                    status = '∅'
                else:
                    wrong += 1
                    method = 'brute_wrong'
                    status = '✗'

                if ans != answer or elapsed > 1.0:
                    print(f"[{i+1}/{len(problems)}] {p['id']}: existing={repr(existing)!r} "
                          f"brute={repr(ans)!r} exp={repr(answer)!r} [{status}] {elapsed:.1f}s")

                rec = {'id': p['id'], 'got': ans or '', 'correct': ans==answer,
                       'method': method,
                       'op_map': {op: list(c) for op,(rl,rr,rres,c) in (cfg or {}).items() if isinstance(c,str)} if cfg else {},
                       'bijection': bij or {}}

            out.write(json.dumps(rec) + '\n')
            out.flush()

    print(f"\n{'='*50}")
    print(f"RESULTS: {correct}/{len(problems)} ({100*correct/len(problems):.1f}%)")
    print(f"  wrong={wrong}, empty={empty}")
    if new_ops:
        print(f"New ops discovered: {dict(new_ops)}")


if __name__ == '__main__':
    main()
