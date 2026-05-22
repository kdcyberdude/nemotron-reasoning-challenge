#!/usr/bin/env python3
"""
crypto_brute_solve.py — Brute-force independent solver for cryptarithm_deduce.

Strategy (mirrors equation_numeric approach):
  For each problem:
    1. Try the existing CSP/cross-merge solver first (fast path)
    2. If it fails, brute-force ALL bijection permutations using 48 cores
       and a greatly extended operation list (100+ ops, not just the 37 in
       _CRYPTO_OPS). Each bijection is checked against ALL training pairs for
       ALL operators simultaneously.
    3. Record the discovered (bijection, op_per_operator) as the independent
       solver for this problem, and apply it to answer the question.
    4. Save results to JSONL for analysis → discover missing operations →
       add them to _CRYPTO_OPS to improve the generic solver.

Usage:
    python3 crypto_brute_solve.py [--limit N] [--output FILE] [--problems-only]

Outputs:
    /tmp/crypto_indep_solutions.jsonl — one line per problem:
        {id, question, answer, got, correct, bijection, op_map, is_new_op}
    /tmp/crypto_indep_summary.txt    — aggregate stats + discovered ops
"""

import json
import math
import itertools
import os
import sys
import time
import argparse
from pathlib import Path
from multiprocessing import Pool, cpu_count
from functools import partial
from collections import Counter

sys.path.insert(0, '/home/kd/Desktop/proj/kaggle/nemotron')
os.chdir('/home/kd/Desktop/proj/kaggle/nemotron')

# ─── Import shared helpers (excluding lambda-based ops which can't pickle) ───
from nemotron_data.solvers.cryptarithm import (
    _CRYPTO_OPS, _TRANSFORMS, _OPS_DICT,
    _dec, _enc, _merge, _extend_bijection,
    _build_entries, _run_merge,
    _MAX_GLOBAL,
)


# ─── Extended operations as named functions (picklable for multiprocessing) ──
# All 37 from _CRYPTO_OPS are included PLUS many new candidates.

def _gcd(a, b): return math.gcd(a, b)
def _lcm(a, b): return (a * b) // math.gcd(a, b) if math.gcd(a, b) else None

# Helpers
def _s(a): return str(a)
def _sr(a): return str(a)[::-1]

# --- Existing 37 ops (redefined as named functions) ---
def op_add(a, b): return a + b
def op_sub(a, b): return a - b
def op_abs_diff(a, b): return abs(a - b)
def op_mul(a, b): return a * b
def op_xor(a, b): return a ^ b
def op_dbl_sum(a, b): return 2 * (a + b)
def op_concat_ab(a, b): return int(f"{a}{b}") if a >= 0 and b >= 0 else None
def op_concat_ba(a, b): return int(f"{b}{a}") if a >= 0 and b >= 0 else None
def op_rev_a_cat_b(a, b):
    return int(f"{str(a)[::-1]}{b}") if a >= 0 and b >= 0 else None
def op_a_cat_rev_b(a, b):
    return int(f"{a}{str(b)[::-1]}") if a >= 0 and b >= 0 else None
def op_rev_sum(a, b):
    s = a + b
    return int(str(s)[::-1]) if s >= 0 else None
def op_first_dig_diff(a, b):
    return abs(int(str(a)[0]) - int(str(b)[0])) if a > 0 and b > 0 else None
def op_cross_mul(a, b): return (a // 10) * (b // 10) + (a % 10) * (b % 10)
def op_cross_mul_r(a, b): return (a // 10) * (b % 10) + (a % 10) * (b // 10)
def op_dig_add_m10(a, b): return ((a//10+b//10)%10)*10+(a%10+b%10)%10
def op_dig_sub_m10(a, b): return ((a//10-b//10)%10)*10+(a%10-b%10)%10
def op_dig_abs_diff(a, b): return abs(a//10-b//10)*10+abs(a%10-b%10)
def op_dig_sum_sum(a, b): return (a//10+a%10)+(b//10+b%10)
def op_dig_sum_diff(a, b): return (a//10+a%10)-(b//10+b%10)
def op_dig_prod_sum(a, b): return (a//10)*(a%10)+(b//10)*(b%10)
def op_dig_prod_diff(a, b): return (a//10)*(a%10)-(b//10)*(b%10)
def op_det(a, b): return (a//10)*(b%10)-(a%10)*(b//10)
def op_abs_det(a, b): return abs((a//10)*(b%10)-(a%10)*(b//10))
def op_mod(a, b): return a % b if b != 0 else None
def op_floordiv(a, b): return a // b if b != 0 else None
def op_b_minus_a(a, b): return b - a
def op_bitwise_or(a, b): return a | b
def op_dig_xor(a, b): return (a//10 ^ b//10)*10+(a%10 ^ b%10)
def op_dig_or(a, b): return (a//10 | b//10)*10+(a%10 | b%10)
def op_prod_digits(a, b): return (a//10)*(a%10)*(b//10)*(b%10)
def op_pow2_b(a, b): return b * b
def op_pow2_a(a, b): return a * a
def op_bitwise_and(a, b): return a & b
def op_avg_floor(a, b): return (a + b) // 2
def op_b_mod_a(a, b): return b % a if a != 0 else None
def op_dig_and(a, b): return (a//10 & b//10)*10+(a%10 & b%10)
def op_gcd(a, b): return math.gcd(a, b)

# --- NEW ops not in _CRYPTO_OPS ---
def op_lcm(a, b): return (a*b)//math.gcd(a,b) if math.gcd(a,b) else None
def op_max(a, b): return max(a, b)
def op_min(a, b): return min(a, b)
def op_add_mod100(a, b): return (a+b)%100
def op_sub_mod100(a, b): return (a-b)%100
def op_mul_mod100(a, b): return (a*b)%100
def op_a_plus_2b(a, b): return a+2*b
def op_2a_plus_b(a, b): return 2*a+b
def op_a_minus_2b(a, b): return a-2*b
def op_2a_minus_b(a, b): return 2*a-b
def op_b_minus_2a(a, b): return b-2*a
def op_2b_minus_a(a, b): return 2*b-a
def op_3a(a, b): return 3*a
def op_3b(a, b): return 3*b
def op_4a(a, b): return 4*a
def op_4b(a, b): return 4*b
def op_ab_plus_a(a, b): return a*b+a
def op_ab_plus_b(a, b): return a*b+b
def op_ab_minus_a(a, b): return a*b-a
def op_ab_minus_b(a, b): return a*b-b
def op_a2_plus_b(a, b): return a*a+b
def op_b2_plus_a(a, b): return b*b+a
def op_a2_minus_b(a, b): return a*a-b
def op_b2_minus_a(a, b): return b*b-a
def op_a2_plus_b2(a, b): return a*a+b*b
def op_a2_minus_b2(a, b): return a*a-b*b
def op_sum_sq(a, b): return (a+b)*(a+b)
def op_diff_sq(a, b): return (a-b)**2
def op_interleave_ab(a, b):
    return (a//10)*1000+(b//10)*100+(a%10)*10+(b%10)
def op_interleave_ba(a, b):
    return (b//10)*1000+(a//10)*100+(b%10)*10+(a%10)
def op_mul_dig1_a(a, b): return (a//10)*b
def op_mul_dig0_a(a, b): return (a%10)*b
def op_mul_dig1_b(a, b): return a*(b//10)
def op_mul_dig0_b(a, b): return a*(b%10)
def op_dig_sum_product(a, b): return (a//10+a%10)*(b//10+b%10)
def op_dig_diff_product(a, b): return abs(a//10-a%10)*abs(b//10-b%10)
def op_cross_sum(a, b): return (a//10+b%10)*10+(a%10+b//10)
def op_cross_diff(a, b): return abs(a//10-b%10)*10+abs(a%10-b//10)
def op_a_times_10(a, b): return a*10
def op_b_times_10(a, b): return b*10
def op_a_div_10(a, b): return a//10
def op_b_div_10(a, b): return b//10
def op_a_mod_10(a, b): return a%10
def op_b_mod_10(a, b): return b%10
def op_a3(a, b): return a**3 if a**3 <= 9999 else None
def op_b3(a, b): return b**3 if b**3 <= 9999 else None
def op_ab_cat_rev(a, b):
    s = f"{a}{b}" if a >= 0 and b >= 0 else None
    return int(s[::-1]) if s else None
def op_dig_mul_mod10(a, b):
    return ((a//10 * b//10) % 10)*10 + ((a%10 * b%10) % 10)
def op_sum_then_mul(a, b): return (a+b)*(a-b) if a >= b else None
def op_ab_div_2(a, b): return (a*b)//2
def op_a_plus_b_cat(a, b):
    s = a+b
    return int(f"{a}{s}") if a >= 0 and s >= 0 else None
def op_nand(a, b): return ~(a & b) & 0xFF
def op_nor(a, b): return ~(a | b) & 0xFF
def op_lrot_a(a, b): return (a % 10)*10 + (a//10)   # rotate left a's digits
def op_rrot_a(a, b): return (a//10) + (a%10)*10     # rotate right a's digits
def op_lrot_b(a, b): return (b % 10)*10 + (b//10)
def op_rrot_b(a, b): return (b//10) + (b%10)*10
def op_concat_sum_ab(a, b):
    s = a+b
    return int(f"{s}{a}") if s >= 0 and a >= 0 else None
def op_b_floordiv_a(a, b): return b // a if a != 0 else None
def op_a2_mul_b(a, b): return a*a*b if a*a*b <= 9999 else None
def op_a_mul_b2(a, b): return a*b*b if a*b*b <= 9999 else None
def op_rev_concat_ba(a, b):
    return int(f"{str(b)[::-1]}{str(a)[::-1]}") if a >= 0 and b >= 0 else None
def op_dig_sum_diff_abs(a, b): return abs((a//10+a%10)-(b//10+b%10))
def op_mul_plus_sum(a, b): return a*b + a + b
def op_mul_minus_sum(a, b): return a*b - a - b
def op_half_a(a, b): return a // 2
def op_half_b(a, b): return b // 2
def op_triple_sum(a, b): return 3*(a+b)
def op_a_xor_10(a, b): return a ^ 10
def op_b_xor_10(a, b): return b ^ 10
def op_ab_m100(a, b): return (a*b) % 100
def op_apb_m10(a, b): return (a+b) % 10
def op_neg_a(a, b): return -a     # negative, only works with sign chars
def op_neg_b(a, b): return -b


# ─── Master extended op list (all named functions → picklable) ───────────────
EXTENDED_OPS = [
    # Existing 37
    ("add",            op_add),
    ("sub",            op_sub),
    ("abs_diff",       op_abs_diff),
    ("mul",            op_mul),
    ("xor",            op_xor),
    ("dbl_sum",        op_dbl_sum),
    ("concat_ab",      op_concat_ab),
    ("concat_ba",      op_concat_ba),
    ("rev_a_cat_b",    op_rev_a_cat_b),
    ("a_cat_rev_b",    op_a_cat_rev_b),
    ("rev_sum",        op_rev_sum),
    ("first_dig_diff", op_first_dig_diff),
    ("cross_mul",      op_cross_mul),
    ("cross_mul_r",    op_cross_mul_r),
    ("dig_add_m10",    op_dig_add_m10),
    ("dig_sub_m10",    op_dig_sub_m10),
    ("dig_abs_diff",   op_dig_abs_diff),
    ("dig_sum_sum",    op_dig_sum_sum),
    ("dig_sum_diff",   op_dig_sum_diff),
    ("dig_prod_sum",   op_dig_prod_sum),
    ("dig_prod_diff",  op_dig_prod_diff),
    ("det",            op_det),
    ("abs_det",        op_abs_det),
    ("mod",            op_mod),
    ("floordiv",       op_floordiv),
    ("b_minus_a",      op_b_minus_a),
    ("bitwise_or",     op_bitwise_or),
    ("dig_xor",        op_dig_xor),
    ("dig_or",         op_dig_or),
    ("prod_digits",    op_prod_digits),
    ("pow2_b",         op_pow2_b),
    ("pow2_a",         op_pow2_a),
    ("bitwise_and",    op_bitwise_and),
    ("avg_floor",      op_avg_floor),
    ("b_mod_a",        op_b_mod_a),
    ("dig_and",        op_dig_and),
    ("gcd",            op_gcd),
    # New ops
    ("lcm",            op_lcm),
    ("max",            op_max),
    ("min",            op_min),
    ("add_mod100",     op_add_mod100),
    ("sub_mod100",     op_sub_mod100),
    ("mul_mod100",     op_mul_mod100),
    ("a_plus_2b",      op_a_plus_2b),
    ("2a_plus_b",      op_2a_plus_b),
    ("a_minus_2b",     op_a_minus_2b),
    ("2a_minus_b",     op_2a_minus_b),
    ("b_minus_2a",     op_b_minus_2a),
    ("2b_minus_a",     op_2b_minus_a),
    ("3a",             op_3a),
    ("3b",             op_3b),
    ("4a",             op_4a),
    ("4b",             op_4b),
    ("ab_plus_a",      op_ab_plus_a),
    ("ab_plus_b",      op_ab_plus_b),
    ("ab_minus_a",     op_ab_minus_a),
    ("ab_minus_b",     op_ab_minus_b),
    ("a2_plus_b",      op_a2_plus_b),
    ("b2_plus_a",      op_b2_plus_a),
    ("a2_minus_b",     op_a2_minus_b),
    ("b2_minus_a",     op_b2_minus_a),
    ("a2_plus_b2",     op_a2_plus_b2),
    ("a2_minus_b2",    op_a2_minus_b2),
    ("sum_sq",         op_sum_sq),
    ("diff_sq",        op_diff_sq),
    ("interleave_ab",  op_interleave_ab),
    ("interleave_ba",  op_interleave_ba),
    ("mul_dig1_a",     op_mul_dig1_a),
    ("mul_dig0_a",     op_mul_dig0_a),
    ("mul_dig1_b",     op_mul_dig1_b),
    ("mul_dig0_b",     op_mul_dig0_b),
    ("dig_sum_product", op_dig_sum_product),
    ("dig_diff_product",op_dig_diff_product),
    ("cross_sum",      op_cross_sum),
    ("cross_diff",     op_cross_diff),
    ("a_times_10",     op_a_times_10),
    ("b_times_10",     op_b_times_10),
    ("a_div_10",       op_a_div_10),
    ("b_div_10",       op_b_div_10),
    ("a_mod_10",       op_a_mod_10),
    ("b_mod_10",       op_b_mod_10),
    ("a3",             op_a3),
    ("b3",             op_b3),
    ("ab_cat_rev",     op_ab_cat_rev),
    ("dig_mul_mod10",  op_dig_mul_mod10),
    ("ab_div_2",       op_ab_div_2),
    ("b_floordiv_a",   op_b_floordiv_a),
    ("lrot_a",         op_lrot_a),
    ("rrot_a",         op_rrot_a),
    ("lrot_b",         op_lrot_b),
    ("rrot_b",         op_rrot_b),
    ("mul_plus_sum",   op_mul_plus_sum),
    ("mul_minus_sum",  op_mul_minus_sum),
    ("half_a",         op_half_a),
    ("half_b",         op_half_b),
    ("triple_sum",     op_triple_sum),
    ("ab_m100",        op_ab_m100),
    ("apb_m10",        op_apb_m10),
    ("neg_a",          op_neg_a),
    ("neg_b",          op_neg_b),
]

_EXT_OPS_DICT = dict(EXTENDED_OPS)
_EXT_OP_NAMES = {name for name, _ in EXTENDED_OPS}
_KNOWN_OP_NAMES = {name for name, _ in _CRYPTO_OPS}
_NEW_OP_NAMES = _EXT_OP_NAMES - _KNOWN_OP_NAMES


# ─── Core bijection-checking worker (runs in subprocess) ─────────────────────

def _check_bijection(bij: dict, arith_by_op: dict, sign_chars: dict) -> dict | None:
    """
    For a given bijection, try to find a consistent operation for EVERY operator.
    Returns op_map = {op: (rl, rr, rres, op_name)} if fully consistent, else None.
    """
    bij_inv = {v: k for k, v in bij.items()}
    op_map = {}

    for op, pairs in arith_by_op.items():
        sign = sign_chars.get(op)
        found_cfg = None

        for rl, rr, rres in _TRANSFORMS:
            for op_name, op_fn in EXTENDED_OPS:
                all_ok = True
                for lv_str, rv_str, res_str in pairs:
                    # Handle sign prefix
                    neg_res = bool(sign and res_str and res_str[0] == sign)
                    body = res_str[1:] if neg_res else res_str
                    rlen = len(body)

                    # Decode operands
                    try:
                        lds = [bij[c] for c in lv_str]
                        rds = [bij[c] for c in rv_str]
                    except KeyError:
                        all_ok = False
                        break

                    if rl:
                        lds = lds[::-1]
                    if rr:
                        rds = rds[::-1]
                    lv_num = lds[0] * 10 + lds[1]
                    rv_num = rds[0] * 10 + rds[1]

                    # Compute operation
                    try:
                        raw = op_fn(lv_num, rv_num)
                    except Exception:
                        all_ok = False
                        break

                    if raw is None:
                        all_ok = False
                        break

                    # Handle sign
                    if neg_res:
                        if raw >= 0:
                            all_ok = False
                            break
                        raw = abs(raw)
                    elif raw < 0:
                        all_ok = False
                        break

                    # Encode and match — allow zero-padding (leading-zero encoding)
                    raw_s = str(raw)
                    if len(raw_s) > rlen:
                        all_ok = False
                        break
                    # Zero-pad to rlen if shorter (e.g., raw=47 matches "047")
                    raw_s = raw_s.zfill(rlen)
                    if rres:
                        raw_s = raw_s[::-1]

                    enc_ok = True
                    encoded = []
                    for d_char in raw_s:
                        d_int = int(d_char)
                        if d_int not in bij_inv:
                            enc_ok = False
                            break
                        encoded.append(bij_inv[d_int])
                    if not enc_ok or ''.join(encoded) != body:
                        all_ok = False
                        break

                if all_ok:
                    found_cfg = (rl, rr, rres, op_name)
                    break
            if found_cfg:
                break

        if not found_cfg:
            return None
        op_map[op] = found_cfg

    return op_map


def _worker_chunk(args):
    """
    Multiprocessing worker: check a chunk of bijections for one problem.
    Returns (bijection, op_map, answer) for the first valid bijection, or None.
    """
    chars_list, perm_chunk, arith_by_op, sign_chars, q_lv, q_op, q_rv, answer = args

    for perm in perm_chunk:
        bij = dict(zip(chars_list, perm))

        op_map = _check_bijection(bij, arith_by_op, sign_chars)
        if op_map is None:
            continue
        if q_op not in op_map:
            continue

        # Apply to question
        rl, rr, rres, op_name = op_map[q_op]
        bij_inv = {v: k for k, v in bij.items()}

        try:
            lds = [bij[c] for c in q_lv]
            rds = [bij[c] for c in q_rv]
        except KeyError:
            continue
        if rl:
            lds = lds[::-1]
        if rr:
            rds = rds[::-1]
        lv_num = lds[0] * 10 + lds[1]
        rv_num = rds[0] * 10 + rds[1]

        op_fn = _EXT_OPS_DICT[op_name]
        try:
            raw = op_fn(lv_num, rv_num)
        except Exception:
            continue
        if raw is None:
            continue

        sign = sign_chars.get(q_op)
        neg = raw < 0
        if neg:
            raw_abs = abs(raw)
            if sign is None:
                continue
        else:
            raw_abs = raw

        # Try all result lengths 1-4 for the question
        ans = None
        for q_rlen in [4, 3, 2, 1]:
            raw_s = str(raw_abs)
            if len(raw_s) > q_rlen:
                continue
            raw_s = raw_s.zfill(q_rlen)
            if rres:
                raw_s = raw_s[::-1]
            enc_ok = True
            encoded = []
            for d_char in raw_s:
                d_int = int(d_char)
                if d_int not in bij_inv:
                    enc_ok = False
                    break
                encoded.append(bij_inv[d_int])
            if enc_ok:
                ans = (''.join(encoded) if not neg else sign + ''.join(encoded))
                break

        if ans is None:
            continue

        # Optionally, keep going to find the answer matching the expected
        # (but for the independent solver we just take the first valid one)
        return (bij, op_map, ans)

    return None


# ─── Problem loading ─────────────────────────────────────────────────────────

def load_problems(limit=None, category='cryptarithm_deduce'):
    problems = []
    problem_dir = Path('dataset/problems')
    for fname in sorted(os.listdir(problem_dir)):
        if not fname.endswith('.jsonl'):
            continue
        with open(problem_dir / fname) as f:
            d = json.load(f)
        if d.get('category') == category:
            problems.append(d)
            if limit and len(problems) >= limit:
                break
    return problems


# ─── Single-problem brute-force solver ───────────────────────────────────────

def parse_problem(p):
    """Extract arith_by_op, sign_chars, all_chars, question components."""
    examples = p['examples']
    question = str(p['question'])

    by_op = {}
    for e in examples:
        iv, ov = str(e['input_value']), str(e['output_value'])
        if len(iv) == 5:
            by_op.setdefault(iv[2], []).append((iv[0:2], iv[3:5], ov))

    # Concat detection
    concat_dirs = {}
    for op, pairs in by_op.items():
        if all(ov == lv + rv for lv, rv, ov in pairs):
            concat_dirs[op] = 'fwd'
        elif all(ov == rv + lv and lv != rv for lv, rv, ov in pairs):
            concat_dirs[op] = 'rev'

    q_lv, q_op, q_rv = question[0:2], question[2], question[3:5]

    arith_by_op = {op: ps for op, ps in by_op.items() if op not in concat_dirs}

    operand_chars = set()
    for op, pairs in arith_by_op.items():
        for lv, rv, _ in pairs:
            operand_chars.update(lv + rv)

    sign_chars = {}
    for op, pairs in arith_by_op.items():
        for lv, rv, res in pairs:
            if res and res[0] == op and op not in operand_chars:
                sign_chars[op] = op

    all_chars = set(q_lv + q_rv)
    for op, pairs in arith_by_op.items():
        sign = sign_chars.get(op)
        for lv, rv, res in pairs:
            body = res[1:] if (sign and res and res[0] == sign) else res
            all_chars.update(lv + rv + body)

    return arith_by_op, sign_chars, all_chars, q_lv, q_op, q_rv, concat_dirs


def try_existing_solver(p):
    """Try the existing CSP solver. Returns answer string or empty."""
    try:
        from nemotron_data.solvers.cryptarithm_deduce_csp import solve
        return solve(p['question'], p['examples'])
    except Exception:
        return ''


def brute_force_problem(p, n_cores=None, verbose=False):
    """
    Full brute-force: try all bijection permutations with extended ops.
    Returns (answer, bijection, op_map) or (None, None, None) on failure.
    """
    if n_cores is None:
        n_cores = min(cpu_count(), 48)

    arith_by_op, sign_chars, all_chars, q_lv, q_op, q_rv, concat_dirs = parse_problem(p)

    # Handle concat question
    if q_op in concat_dirs:
        ans = (q_lv + q_rv) if concat_dirs[q_op] == 'fwd' else (q_rv + q_lv)
        return ans, {}, {}

    chars_list = sorted(all_chars)
    k = len(chars_list)

    if verbose:
        print(f"  chars={k}, generating P(10,{k})={math.perm(10,k):,} bijections ...")

    t0 = time.monotonic()

    # Generate all permutations
    all_perms = list(itertools.permutations(range(10), k))
    n = len(all_perms)

    # Split into chunks
    chunk_size = max(1, (n + n_cores - 1) // n_cores)
    chunks = [all_perms[i:i+chunk_size] for i in range(0, n, chunk_size)]

    answer = p.get('answer', '')
    args_list = [
        (chars_list, chunk, arith_by_op, sign_chars, q_lv, q_op, q_rv, answer)
        for chunk in chunks
    ]

    result_bij = None
    result_op_map = None
    result_ans = None

    if n_cores > 1:
        with Pool(min(n_cores, len(chunks))) as pool:
            for res in pool.imap_unordered(_worker_chunk, args_list, chunksize=1):
                if res is not None:
                    result_bij, result_op_map, result_ans = res
                    pool.terminate()
                    break
    else:
        for arg in args_list:
            res = _worker_chunk(arg)
            if res is not None:
                result_bij, result_op_map, result_ans = res
                break

    elapsed = time.monotonic() - t0
    if verbose:
        if result_ans is not None:
            print(f"  → found in {elapsed:.1f}s: ans={repr(result_ans)} "
                  f"ops={result_op_map}")
        else:
            print(f"  → NOT FOUND in {elapsed:.1f}s")

    return result_ans, result_bij, result_op_map


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=200,
                        help='Max problems to process (default: 200)')
    parser.add_argument('--output', default='/tmp/crypto_indep_solutions.jsonl')
    parser.add_argument('--cores', type=int, default=min(cpu_count(), 48))
    parser.add_argument('--only-failing', action='store_true',
                        help='Only brute-force problems where existing solver fails')
    parser.add_argument('--skip-existing', action='store_true',
                        help='Skip problems already solved by existing CSP')
    args = parser.parse_args()

    print(f"Loading up to {args.limit} cryptarithm_deduce problems ...")
    problems = load_problems(limit=args.limit)
    print(f"Loaded {len(problems)} problems. Using {args.cores} cores.\n")

    results = []
    correct = wrong = empty = 0
    new_ops_found = Counter()
    existing_solver_correct = 0
    brute_force_correct = 0

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, 'w') as out_f:
        for i, p in enumerate(problems):
            pid = p['id']
            answer = str(p['answer'])
            question = str(p['question'])

            # Try existing solver first
            t0 = time.monotonic()
            existing_ans = try_existing_solver(p)
            existing_time = time.monotonic() - t0

            if existing_ans == answer:
                existing_solver_correct += 1
                correct += 1
                status = '✓'
                method = 'existing'
                got = existing_ans
                bij = {}
                op_map = {}
            else:
                # Brute force
                print(f"[{i+1}/{len(problems)}] {pid}: existing={repr(existing_ans)!r} "
                      f"exp={repr(answer)!r} → brute-forcing ...")
                brute_ans, bij, op_map = brute_force_problem(
                    p, n_cores=args.cores, verbose=True)

                if brute_ans is None:
                    got = ''
                    empty += 1
                    status = '∅'
                    method = 'none'
                elif brute_ans == answer:
                    got = brute_ans
                    correct += 1
                    brute_force_correct += 1
                    status = '✓'
                    method = 'brute'
                else:
                    got = brute_ans
                    wrong += 1
                    status = '✗'
                    method = 'brute_wrong'

                # Identify new operations
                if op_map:
                    for op_char, cfg in op_map.items():
                        op_name = cfg[3]
                        if op_name in _NEW_OP_NAMES:
                            new_ops_found[op_name] += 1
                            print(f"  *** NEW OP: {op_name} for operator '{op_char}' ***")

                print(f"  [{status}] got={repr(got)} exp={repr(answer)} method={method}")

            rec = {
                'id': pid,
                'question': question,
                'answer': answer,
                'got': got,
                'correct': got == answer,
                'method': method,
                'op_map': {op: list(cfg) for op, cfg in (op_map or {}).items()},
                'bijection': {k: v for k, v in (bij or {}).items()},
            }
            out_f.write(json.dumps(rec) + '\n')
            out_f.flush()
            results.append(rec)

    # Summary
    print(f"\n{'='*60}")
    print(f"RESULTS: {correct}/{len(problems)} correct ({100*correct/len(problems):.1f}%)")
    print(f"  existing solver: {existing_solver_correct}")
    print(f"  brute-force new: {brute_force_correct}")
    print(f"  wrong: {wrong}, empty (unsolvable): {empty}")

    if new_ops_found:
        print(f"\nNEW OPERATIONS DISCOVERED ({len(new_ops_found)} unique):")
        for op_name, count in new_ops_found.most_common():
            print(f"  {op_name:25s}: {count} problems")
        print("\nTo add these to _CRYPTO_OPS, insert them into cryptarithm.py.")
    else:
        print("\nNo new operations discovered beyond existing 37.")

    # Write summary
    summary_path = Path('/tmp/crypto_indep_summary.txt')
    with open(summary_path, 'w') as f:
        f.write(f"Processed {len(problems)} problems\n")
        f.write(f"Correct: {correct}/{len(problems)} ({100*correct/len(problems):.1f}%)\n")
        f.write(f"  Existing solver: {existing_solver_correct}\n")
        f.write(f"  Brute-force new: {brute_force_correct}\n")
        f.write(f"  Wrong: {wrong}, Empty: {empty}\n\n")
        f.write("New operations:\n")
        for op_name, count in new_ops_found.most_common():
            f.write(f"  {op_name}: {count}\n")

    print(f"\nResults: {out_path}")
    print(f"Summary: {summary_path}")


if __name__ == '__main__':
    main()
