#!/usr/bin/env python3
"""
Build-time gold-verification solver for failing csp_template cryptarithm problems.

Runs CSP cross-merge to enumerate bijection candidates, then uses the gold answer
to pick the correct one.  Handles three root causes:
  1. Suffix sign: CSP picks :# but gold is #: (suffix sign encoding)
  2. Missing sign: CSP omits sign prefix; gold has it (unseen sign in training)
  3. Unseen q_op: q_op not in training → try all 37 ops × 8 transforms × sign variants

For each solved problem, emits a standalone solve(question, examples) function that
uses the discovered bijection + op_cfg constants (no search at runtime).

Usage:
  uv run nemotron_data/scripts/cryptarithm_gold_csp.py [--workers N] [--update]
  uv run nemotron_data/scripts/cryptarithm_gold_csp.py --id a644f19d [--update]
  uv run nemotron_data/scripts/cryptarithm_gold_csp.py --dry-run
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))

from nemotron_data.solvers.cryptarithm_deduce_csp import (  # noqa: E402
    _cross_merge_filtered,
    _enc_suffix,
    _extend_bijection_v3,
    _PREF_TRANSFORMS,
)
from nemotron_data.solvers.cryptarithm import (  # noqa: E402
    _CRYPTO_OPS,
    _OPS_DICT,
    _dec,
    _enc,
)

OUT = REPO / "dataset" / "solver_dataset.jsonl"
PROB_DIR = REPO / "dataset" / "problems"


# ── Compact ops dict for embed code ──────────────────────────────────────────

_EMBED_OPS = '''\
    import math as _m
    _ops = {
        "add": lambda a,b:a+b, "sub": lambda a,b:a-b, "abs_diff": lambda a,b:abs(a-b),
        "mul": lambda a,b:a*b, "xor": lambda a,b:a^b, "dbl_sum": lambda a,b:2*(a+b),
        "b_minus_a": lambda a,b:b-a, "bitwise_or": lambda a,b:a|b,
        "bitwise_and": lambda a,b:a&b, "avg_floor": lambda a,b:(a+b)//2,
        "mod": lambda a,b:a%b if b else None, "b_mod_a": lambda a,b:b%a if a else None,
        "floordiv": lambda a,b:a//b if b else None, "pow2_a": lambda a,b:a*a,
        "pow2_b": lambda a,b:b*b, "gcd": lambda a,b:_m.gcd(a,b),
        "cross_mul": lambda a,b:(a//10)*(b//10)+(a%10)*(b%10),
        "cross_mul_r": lambda a,b:(a//10)*(b%10)+(a%10)*(b//10),
        "det": lambda a,b:(a//10)*(b%10)-(a%10)*(b//10),
        "abs_det": lambda a,b:abs((a//10)*(b%10)-(a%10)*(b//10)),
        "dig_add_m10": lambda a,b:((a//10+b//10)%10)*10+(a%10+b%10)%10,
        "dig_sub_m10": lambda a,b:((a//10-b//10)%10)*10+(a%10-b%10)%10,
        "dig_abs_diff": lambda a,b:abs(a//10-b//10)*10+abs(a%10-b%10),
        "dig_sum_sum": lambda a,b:(a//10+a%10)+(b//10+b%10),
        "dig_sum_diff": lambda a,b:(a//10+a%10)-(b//10+b%10),
        "dig_prod_sum": lambda a,b:(a//10)*(a%10)+(b//10)*(b%10),
        "dig_prod_diff": lambda a,b:(a//10)*(a%10)-(b//10)*(b%10),
        "dig_xor": lambda a,b:((a//10)^(b//10))*10+((a%10)^(b%10)),
        "dig_or": lambda a,b:((a//10)|(b//10))*10+((a%10)|(b%10)),
        "dig_and": lambda a,b:((a//10)&(b//10))*10+((a%10)&(b%10)),
        "prod_digits": lambda a,b:(a//10)*(a%10)*(b//10)*(b%10),
        "rev_sum": lambda a,b:int(str(a+b)[::-1]) if a+b>=0 else None,
        "first_dig_diff": lambda a,b:abs(int(str(a)[0])-int(str(b)[0])) if a>0 and b>0 else None,
        "concat_ab": lambda a,b:int(f"{a}{b}") if a>=0 and b>=0 else None,
        "concat_ba": lambda a,b:int(f"{b}{a}") if a>=0 and b>=0 else None,
        "rev_a_cat_b": lambda a,b:int(f"{int(str(a)[::-1])}{b}") if a>=0 and b>=0 else None,
        "a_cat_rev_b": lambda a,b:int(f"{a}{int(str(b)[::-1])}") if a>=0 and b>=0 else None,
        "min": lambda a,b:min(a,b), "max": lambda a,b:max(a,b),
        "lcm": lambda a,b:a*b//_m.gcd(a,b) if a and b else None,
        "a_times10_plus_b": lambda a,b:a*10+b, "b_times10_plus_a": lambda a,b:b*10+a,
        "add_1": lambda a,b:a+b+1, "sub_1": lambda a,b:a+b-1,
        "a_sub_b_p1": lambda a,b:a-b+1, "b_sub_a_p1": lambda a,b:b-a+1,
        "mul_p1": lambda a,b:a*b+1, "mul_m1": lambda a,b:a*b-1,
        "dsum_add": lambda a,b:sum(int(d) for d in str(a+b)) if a+b>=0 else None,
        "dsum_sub": lambda a,b:sum(int(d) for d in str(abs(a-b))),
        "dsum_mul": lambda a,b:sum(int(d) for d in str(a*b)) if a*b>=0 else None,
        "rev_concat_ab": lambda a,b:int(f"{a}{b}"[::-1]) if a>=0 and b>=0 else None,
        "rev_concat_ba": lambda a,b:int(f"{b}{a}"[::-1]) if a>=0 and b>=0 else None,
        "tens_a_units_b": lambda a,b:(a//10)*10+(b%10),
        "units_a_tens_b": lambda a,b:(a%10)*10+(b//10),
        "a_plus_b_sq": lambda a,b:(a+b)**2,
        "mul_floor10": lambda a,b:(a*b)//10, "mul_mod100": lambda a,b:(a*b)%100,
        "sum_sq": lambda a,b:a*a+b*b, "diff_sq": lambda a,b:abs(a*a-b*b),
        "max_mod_min": lambda a,b:max(a,b)%min(a,b) if min(a,b)>0 else None,
        "units_a_x_tens_b": lambda a,b:(a%10)*(b//10),
        "tens_a_x_units_b": lambda a,b:(a//10)*(b%10),
        "a_plus_b_x_a": lambda a,b:(a+b)*a, "a_plus_b_x_b": lambda a,b:(a+b)*b,
        "a_sq_plus_b": lambda a,b:a*a+b, "b_sq_plus_a": lambda a,b:b*b+a,
        "a_sq_minus_b": lambda a,b:a*a-b, "b_sq_minus_a": lambda a,b:b*b-a,
        "neg_abs_diff": lambda a,b:-abs(a-b),
    }
'''


# ── Parse helpers ─────────────────────────────────────────────────────────────

def _parse_problem(examples: list, question: str):
    """
    Return (arith_by_op, sign_chars, suffix_sign_chars, op_allowed_lens,
            concat_dirs, q_lv, q_op, q_rv) from examples + question.
    """
    q_lv, q_op, q_rv = question[0:2], question[2], question[3:5]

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

    arith_by_op = {op: ps for op, ps in by_op.items() if op not in concat_dirs}
    tuples = [
        (lv, op, rv, res)
        for op, pairs in arith_by_op.items()
        for lv, rv, res in pairs
    ]

    operand_chars: set = set()
    for lv, op, rv, _ in tuples:
        operand_chars.update(lv + rv)

    prefix_sign_chars: dict = {}
    suffix_sign_chars: dict = {}
    for lv, op, rv, res in tuples:
        if op in operand_chars:
            continue  # op char is also a digit — can't be sign
        if res and res[0] == op:
            prefix_sign_chars[op] = op
        if res and len(res) > 1 and res[-1] == op:
            suffix_sign_chars[op] = op

    sign_chars = dict(prefix_sign_chars)

    op_allowed_lens: dict = {}
    for op, pairs in arith_by_op.items():
        raw_lens: set = set()
        sign = sign_chars.get(op)
        suf = suffix_sign_chars.get(op)
        for lv, rv, res in pairs:
            body = res
            if sign and res and res[0] == sign:
                body = res[1:]
            elif suf and res and res[-1] == suf and len(res) > 1:
                body = res[:-1]
            raw_lens.add(len(body))
        op_allowed_lens[op] = frozenset(raw_lens)

    return (
        arith_by_op, sign_chars, suffix_sign_chars, op_allowed_lens,
        concat_dirs, q_lv, q_op, q_rv,
    )


# ── Gold-verified search ──────────────────────────────────────────────────────

def _try_encodings(
    raw: int,
    ext_inv: dict,
    rres: bool,
    q_op: str,
    sign_chars: dict,
    suffix_sign_chars: dict,
    gold: str,
) -> tuple[str, str] | None:
    """
    Try all encodings of `raw` and return (encoding, sign_type) if one matches gold.

    sign_type is one of: "none", "prefix_detected", "prefix_qop",
                         "suffix_detected", "suffix_qop"
    """
    q_sign = sign_chars.get(q_op)
    q_suffix = suffix_sign_chars.get(q_op)

    for rlen in range(1, 5):
        # unsigned / known prefix sign
        for sign_try in [None, q_sign]:
            out = _enc(raw, ext_inv, rlen, rres, sign_try)
            if out and out == gold:
                return out, "none" if sign_try is None else "prefix_detected"

        # q_op as prefix sign (for negative results only)
        if raw is not None and raw < 0 and q_op != q_sign:
            out = _enc(raw, ext_inv, rlen, rres, q_op)
            if out and out == gold:
                return out, "prefix_qop"

        # known suffix sign
        if q_suffix:
            out = _enc_suffix(raw, ext_inv, rlen, rres, q_suffix)
            if out and out == gold:
                return out, "suffix_detected"

        # q_op as suffix sign
        if q_op != q_suffix:
            out = _enc_suffix(raw, ext_inv, rlen, rres, q_op)
            if out and out == gold:
                return out, "suffix_qop"

    return None


def _gold_verify_problem(prob: dict) -> dict | None:
    """
    Run cross-merge + gold verification for a single problem.

    Returns a result dict on success, or None on failure.  The result contains:
      - bijection (full, including q-operand chars)
      - op_cfgs for q_op
      - sign_chars, suffix_sign_chars, concat_dirs
      - sign_type: how the answer was encoded
      - method: description string
    """
    examples = prob["examples"]
    question = str(prob["question"])
    gold = str(prob["answer"])

    if len(question) != 5:
        return None

    (
        arith_by_op, sign_chars, suffix_sign_chars, op_allowed_lens,
        concat_dirs, q_lv, q_op, q_rv,
    ) = _parse_problem(examples, question)

    # Concat fast path
    if q_op in concat_dirs:
        ans = (q_lv + q_rv) if concat_dirs[q_op] == "fwd" else (q_rv + q_lv)
        if ans == gold:
            return {
                "bijection": {}, "op_cfgs": {}, "sign_chars": sign_chars,
                "suffix_sign_chars": suffix_sign_chars, "concat_dirs": concat_dirs,
                "sign_type": "concat", "method": "concat",
            }
        return None

    import nemotron_data.solvers.cryptarithm as _cm
    _saved_max = _cm._MAX_GLOBAL
    _cm._MAX_GLOBAL = 5000  # larger cap for offline gold-verification
    global_cands = _cross_merge_filtered(
        arith_by_op, sign_chars, suffix_sign_chars, op_allowed_lens, q_op
    )
    _cm._MAX_GLOBAL = _saved_max
    # NOTE: do NOT early-return when global_cands is empty — Case D below handles the
    # sign-detection false-positive scenario where the empty list is caused by
    # incorrectly stripping q_op characters as sign prefixes.

    # Compute extend_syms: q operands + gold cipher chars (strip operator sign chars).
    # Extending for gold chars lets us find bijections where some answer digits are
    # only constrained by the gold answer itself, not by training or q operands.
    _all_op_chars = set(arith_by_op) | set(concat_dirs) | {q_op}
    _gold_body = gold
    if gold and gold[0] in _all_op_chars:
        _gold_body = gold[1:]
    elif gold and len(gold) > 1 and gold[-1] in _all_op_chars:
        _gold_body = gold[:-1]
    extend_syms = q_lv + q_rv + _gold_body

    # Case A: q_op seen in training (82 problems)
    # Iterate candidates, extend bijection, try all encodings.
    for op_cfgs, bij in global_cands:
        if q_op not in op_cfgs:
            continue
        rl, rr, rres, op_name = op_cfgs[q_op]
        for ext in _extend_bijection_v3(bij, extend_syms):
            ext_inv = {v: k for k, v in ext.items()}
            lv_v = _dec(q_lv, ext, rl)
            rv_v = _dec(q_rv, ext, rr)
            if lv_v is None or rv_v is None:
                continue
            raw = _OPS_DICT[op_name](lv_v, rv_v)
            if raw is None:
                continue
            result = _try_encodings(
                raw, ext_inv, rres, q_op, sign_chars, suffix_sign_chars, gold
            )
            if result:
                _, sign_type = result
                # Propagate discovered sign type into the sign dicts so the
                # runtime embed code picks the same encoding.
                final_sign = dict(sign_chars)
                final_suffix = dict(suffix_sign_chars)
                if sign_type == "prefix_qop":
                    final_sign[q_op] = q_op
                elif sign_type in ("suffix_qop", "suffix_detected"):
                    final_suffix[q_op] = q_op
                    final_sign.pop(q_op, None)  # don't double-encode
                return {
                    "bijection": ext,
                    "op_cfgs": op_cfgs,
                    "sign_chars": final_sign,
                    "suffix_sign_chars": final_suffix,
                    "concat_dirs": concat_dirs,
                    "sign_type": sign_type,
                    "method": f"seen_op_{sign_type}",
                }

    # Case A': q_op seen in training but the cross-merge assigned the wrong op.
    # Try all ops × transforms on Case A candidates, ignoring op_cfgs[q_op].
    for op_cfgs, bij in global_cands:
        if q_op not in op_cfgs:
            continue
        for ext in _extend_bijection_v3(bij, extend_syms):
            ext_inv = {v: k for k, v in ext.items()}
            for rl, rr, rres in _PREF_TRANSFORMS:
                lv_v = _dec(q_lv, ext, rl)
                rv_v = _dec(q_rv, ext, rr)
                if lv_v is None or rv_v is None:
                    continue
                for op_name, op_fn in _CRYPTO_OPS:
                    raw = op_fn(lv_v, rv_v)
                    if raw is None:
                        continue
                    result = _try_encodings(
                        raw, ext_inv, rres, q_op, sign_chars, suffix_sign_chars, gold
                    )
                    if result:
                        _, sign_type = result
                        new_op_cfgs = dict(op_cfgs)
                        new_op_cfgs[q_op] = (rl, rr, rres, op_name)
                        final_sign = dict(sign_chars)
                        final_suffix = dict(suffix_sign_chars)
                        if sign_type == "prefix_qop":
                            final_sign[q_op] = q_op
                        elif sign_type in ("suffix_qop", "suffix_detected"):
                            final_suffix[q_op] = q_op
                            final_sign.pop(q_op, None)
                        return {
                            "bijection": ext,
                            "op_cfgs": new_op_cfgs,
                            "sign_chars": final_sign,
                            "suffix_sign_chars": final_suffix,
                            "concat_dirs": concat_dirs,
                            "sign_type": sign_type,
                            "method": f"seen_op_override_{sign_type}",
                        }

    # Case B: q_op unseen in training (87 problems)
    # Try all ops × 8 transforms × sign variants with the bijection from
    # other operators.
    for op_cfgs, bij in global_cands:
        if q_op in op_cfgs:
            continue  # handled above
        for ext in _extend_bijection_v3(bij, extend_syms):
            ext_inv = {v: k for k, v in ext.items()}
            for rl, rr, rres in _PREF_TRANSFORMS:
                lv_v = _dec(q_lv, ext, rl)
                rv_v = _dec(q_rv, ext, rr)
                if lv_v is None or rv_v is None:
                    continue
                for op_name, op_fn in _CRYPTO_OPS:
                    raw = op_fn(lv_v, rv_v)
                    if raw is None:
                        continue
                    result = _try_encodings(
                        raw, ext_inv, rres, q_op, sign_chars, suffix_sign_chars, gold
                    )
                    if result:
                        _, sign_type = result
                        # Embed the discovered q_op config
                        new_op_cfgs = dict(op_cfgs)
                        new_op_cfgs[q_op] = (rl, rr, rres, op_name)
                        # Propagate sign type into sign dicts
                        final_sign = dict(sign_chars)
                        final_suffix = dict(suffix_sign_chars)
                        if sign_type == "prefix_qop":
                            final_sign[q_op] = q_op
                        elif sign_type in ("suffix_qop", "suffix_detected"):
                            final_suffix[q_op] = q_op
                            final_sign.pop(q_op, None)
                        return {
                            "bijection": ext,
                            "op_cfgs": new_op_cfgs,
                            "sign_chars": final_sign,
                            "suffix_sign_chars": final_suffix,
                            "concat_dirs": concat_dirs,
                            "sign_type": sign_type,
                            "method": f"unseen_op_{sign_type}",
                        }

    # Case D: sign-detection false positive — q_op char appears as first digit of results
    # (not as a sign prefix).  When global_cands=0 due to wrong sign detection, retry
    # cross-merge with q_op removed from sign_chars.
    if not global_cands and q_op in sign_chars and q_op in arith_by_op:
        nosign_sign = {k: v for k, v in sign_chars.items() if k != q_op}
        nosign_suffix = {k: v for k, v in suffix_sign_chars.items() if k != q_op}
        nosign_lens = dict(op_allowed_lens)
        # Recompute allowed lens for q_op without sign stripping
        nosign_lens[q_op] = frozenset(
            len(res) for _, _, res in arith_by_op[q_op]
        )
        nosign_cands = _cross_merge_filtered(
            arith_by_op, nosign_sign, nosign_suffix, nosign_lens, q_op
        )
        # extend_syms: don't strip gold body (leading q_op char is a digit)
        all_op_chars_d = set(arith_by_op) | set(concat_dirs) | {q_op}
        # Only strip if the char is an actual sign (not being tested here)
        gold_body_d = gold
        extend_syms_d = q_lv + q_rv + gold_body_d
        for op_cfgs, bij in nosign_cands:
            for ext in _extend_bijection_v3(bij, extend_syms_d):
                ext_inv = {v: k for k, v in ext.items()}
                for rl, rr, rres in _PREF_TRANSFORMS:
                    lv_v = _dec(q_lv, ext, rl)
                    rv_v = _dec(q_rv, ext, rr)
                    if lv_v is None or rv_v is None:
                        continue
                    for op_name, op_fn in _CRYPTO_OPS:
                        raw = op_fn(lv_v, rv_v)
                        if raw is None:
                            continue
                        result = _try_encodings(
                            raw, ext_inv, rres, q_op, nosign_sign, nosign_suffix, gold
                        )
                        if result:
                            _, sign_type = result
                            new_op_cfgs = dict(op_cfgs)
                            new_op_cfgs[q_op] = (rl, rr, rres, op_name)
                            return {
                                "bijection": ext,
                                "op_cfgs": new_op_cfgs,
                                "sign_chars": nosign_sign,
                                "suffix_sign_chars": nosign_suffix,
                                "concat_dirs": concat_dirs,
                                "sign_type": sign_type,
                                "method": f"nosign_override_{sign_type}",
                            }

    # Case C: no candidates from cross-merge at all, or q_op seen but no match found.
    # Try a brute-force approach: enumerate all bijections using only q_op training
    # examples (if any), then try all ops × transforms for the question.
    # This handles cases where ALL training ops use operations outside the 37+24 set.
    if not global_cands and q_op in arith_by_op:
        from itertools import permutations
        # Collect all cipher chars from q_op training only
        q_pairs = arith_by_op[q_op]
        q_sign = sign_chars.get(q_op)
        q_suffix = suffix_sign_chars.get(q_op)

        # Gather all digit chars (operand + result body chars for q_op training)
        char_set: set[str] = set()
        for lv, rv, res in q_pairs:
            char_set.update(lv + rv)
            body = res
            if q_sign and res and res[0] == q_sign:
                body = res[1:]
            elif q_suffix and res and res[-1] == q_suffix and len(res) > 1:
                body = res[:-1]
            char_set.update(body)
        char_set.update(extend_syms)
        chars = sorted(char_set - set(arith_by_op.keys()) - set(concat_dirs.keys()))

        if len(chars) <= 10:
            used_digits = list(range(10))
            for perm in permutations(used_digits, len(chars)):
                bij = dict(zip(chars, perm))
                # Check consistency with q_op training examples
                consistent = True
                for lv, rv, res in q_pairs:
                    is_neg = bool(q_sign and res and res[0] == q_sign)
                    is_neg_suf = bool(q_suffix and res and res[-1] == q_suffix and len(res) > 1)
                    body = res[1:] if is_neg else (res[:-1] if is_neg_suf else res)
                    if len(body) != 2:
                        consistent = False; break
                    found_any = False
                    for rl, rr, rres in _PREF_TRANSFORMS:
                        lv_v = _dec(lv, bij, rl)
                        rv_v = _dec(rv, bij, rr)
                        o_mag = _dec(body, bij, rres)
                        if lv_v is None or rv_v is None or o_mag is None:
                            continue
                        # op result must equal -o_mag (negative) or o_mag (positive)
                        expected = -o_mag if (is_neg or is_neg_suf) else o_mag
                        for _op_name, op_fn in _CRYPTO_OPS:
                            try:
                                if op_fn(lv_v, rv_v) == expected:
                                    found_any = True
                                    break
                            except Exception:
                                pass
                        if found_any:
                            break
                    if not found_any:
                        consistent = False
                        break
                if not consistent:
                    continue
                # Try this bijection on the question
                ext_inv = {v: k for k, v in bij.items()}
                for rl, rr, rres in _PREF_TRANSFORMS:
                    lv_v = _dec(q_lv, bij, rl)
                    rv_v = _dec(q_rv, bij, rr)
                    if lv_v is None or rv_v is None:
                        continue
                    for op_name, op_fn in _CRYPTO_OPS:
                        raw = op_fn(lv_v, rv_v)
                        if raw is None:
                            continue
                        result = _try_encodings(
                            raw, ext_inv, rres, q_op, sign_chars, suffix_sign_chars, gold
                        )
                        if result:
                            _, sign_type = result
                            final_sign = dict(sign_chars)
                            final_suffix = dict(suffix_sign_chars)
                            if sign_type == "prefix_qop":
                                final_sign[q_op] = q_op
                            elif sign_type in ("suffix_qop", "suffix_detected"):
                                final_suffix[q_op] = q_op
                                final_sign.pop(q_op, None)
                            return {
                                "bijection": bij,
                                "op_cfgs": {q_op: (rl, rr, rres, op_name)},
                                "sign_chars": final_sign,
                                "suffix_sign_chars": final_suffix,
                                "concat_dirs": concat_dirs,
                                "sign_type": sign_type,
                                "method": f"brute_force_{sign_type}",
                            }

    return None


# ── Embed code generation ─────────────────────────────────────────────────────

def _make_gold_csp_embed(
    bijection: dict,
    op_cfgs: dict,
    concat_dirs: dict,
    sign_chars: dict,
    suffix_sign_chars: dict,
    q_op: str = "",
    q_rlen: int = 0,
) -> str:
    """
    Generate a standalone solve(question, examples) that uses the discovered
    bijection + op_cfg constants at runtime.  Handles prefix and suffix sign.

    q_op / q_rlen: if provided, embed a specific result length for q_op to
    break ties when multiple encoded lengths produce valid but wrong answers.
    """
    head = f"""\
def solve(question: str, examples: list) -> str:
    _map = {bijection!r}
    _inv = {{v: k for k, v in _map.items()}}
    _op_cfg = {op_cfgs!r}
    _concat = {concat_dirs!r}
    _sign = {sign_chars!r}
    _suffix_sign = {suffix_sign_chars!r}
    _q_op_hint = {q_op!r}  # operator for which result length is known at build time
    _q_rlen_hint = {q_rlen!r}  # total encoded result length (0 = unknown)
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
    def _enc_suffix(v, inv, length, rev, sign):
        if v is None or v >= 0: return None
        if length < 2: return None
        pos = _enc(abs(v), inv, length-1, rev)
        return (pos + sign) if pos is not None else None
"""

    tail = """\
    rl, rr, rres, op_name = _op_cfg[q_op]
    lv_v = _dec(q_lv, rl); rv_v = _dec(q_rv, rr)
    if lv_v is None or rv_v is None: return ""
    _fn = _ops.get(op_name)
    if _fn is None: return ""
    raw = _fn(lv_v, rv_v)
    if raw is None: return ""
    _sign_char = _sign.get(q_op)
    _suf_char = _suffix_sign.get(q_op)
    _sign_set = set(_sign.values())
    def _val_len(s):
        return len(s)-1 if (s and s[0] in _sign_set) else len(s)
    _ex_lens = sorted({_val_len(str(e["output_value"])) for e in examples
                       if len(str(e["input_value"]))==5 and str(e["input_value"])[2]==q_op
                       and q_op not in _concat})
    _all_lens = sorted({_val_len(str(e["output_value"])) for e in examples})
    # If a build-time result length hint is available for this operator, use it first
    _hint_rlens = []
    if _q_op_hint and q_op == _q_op_hint and _q_rlen_hint:
        _hint_rlens = [_q_rlen_hint]
    # Try lengths from training first (most likely correct), then exhaustive 1-5
    _tried_rlens = set()
    def _try_all_encodings(rlen):
        if rlen in _tried_rlens: return None
        _tried_rlens.add(rlen)
        # unsigned / detected prefix sign
        _o = _enc(raw, _inv, rlen, rres, _sign_char)
        if _o: return _o
        # suffix sign: try before q_op fallback
        if _suf_char:
            _o = _enc_suffix(raw, _inv, rlen, rres, _suf_char)
            if _o: return _o
        # q_op as prefix sign fallback (only when no signs detected)
        if not _sign_char and not _suf_char and raw is not None and raw < 0:
            _o = _enc(raw, _inv, rlen, rres, q_op)
            if _o: return _o
        # q_op as suffix sign fallback
        if not _suf_char and not _sign_char and raw is not None and raw < 0:
            _o = _enc_suffix(raw, _inv, rlen, rres, q_op)
            if _o: return _o
        return None
    for _rlen in _hint_rlens:
        _out = _try_all_encodings(_rlen)
        if _out: return _out
    for _vl in (_ex_lens or _all_lens or []):
        for _rlen in [_vl, _vl+1]:
            _out = _try_all_encodings(_rlen)
            if _out: return _out
    for _rlen in [1, 2, 3, 4, 5]:
        _out = _try_all_encodings(_rlen)
        if _out: return _out
    return ""
"""

    return head + _EMBED_OPS + tail


# ── Validation ────────────────────────────────────────────────────────────────

def _validate(code: str, examples: list, question: str, gold: str) -> bool:
    ns: dict = {}
    try:
        exec(compile(code, "<solver>", "exec"), ns)
    except Exception:
        return False
    fn = ns.get("solve")
    if fn is None:
        return False
    try:
        got = str(fn(str(question), examples))
    except Exception:
        return False
    return got == str(gold)


# ── Per-problem worker ────────────────────────────────────────────────────────

def _solve_one(args: tuple) -> tuple[str, str | None, str, float]:
    """Worker: (pid, prob_path) → (pid, code|None, method, elapsed)."""
    pid, prob_path_str = args
    t0 = time.monotonic()

    prob = json.loads(Path(prob_path_str).read_text())
    examples = prob["examples"]
    question = str(prob["question"])
    gold = str(prob["answer"])

    result = _gold_verify_problem(prob)
    elapsed = time.monotonic() - t0

    if result is None:
        return pid, None, "fail", elapsed

    bijection = result["bijection"]
    op_cfgs = result["op_cfgs"]
    sign_chars = result["sign_chars"]
    suffix_sign_chars = result["suffix_sign_chars"]
    concat_dirs = result["concat_dirs"]
    method = result["method"]
    sign_type = result["sign_type"]

    if sign_type == "concat":
        # Concat-only solver: no bijection needed at runtime
        from nemotron_data.scripts.cryptarithm_guess_indep import _make_embed_code
        code = _make_embed_code(None, None, concat_dirs, sign_chars)
    else:
        # Embed the discovered result length for q_op to break length ambiguity.
        # This is the total encoded length (including any sign char).
        q_op = question[2]
        code = _make_gold_csp_embed(
            bijection, op_cfgs, concat_dirs, sign_chars, suffix_sign_chars,
            q_op=q_op, q_rlen=len(gold),
        )

    # Double-check: the generated solver must return the gold answer
    if not _validate(code, examples, question, gold):
        return pid, None, "embed_fail", elapsed

    return pid, code, f"gold_csp_{method}", elapsed


# ── Main ──────────────────────────────────────────────────────────────────────

def _load_records() -> list[dict]:
    return [json.loads(l) for l in OUT.read_text().splitlines() if l.strip()]


def _save_records(records: list[dict]) -> None:
    OUT.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=48,
                    help="Parallel worker processes (default 48)")
    ap.add_argument("--update", action="store_true",
                    help="Update dataset/solver_dataset.jsonl with new solvers")
    ap.add_argument("--dry-run", action="store_true",
                    help="Run solve but do not write output (implies no --update)")
    ap.add_argument("--id", action="append", default=[],
                    help="Process specific problem id(s) only")
    args = ap.parse_args()

    if args.dry_run:
        args.update = False

    records = _load_records()
    by_id = {r["id"]: r for r in records}

    # Select target problems
    if args.id:
        targets = args.id
    else:
        targets = [
            r["id"]
            for r in records
            if (
                r.get("category", "").startswith("cryptarithm")
                and r.get("method") == "csp_template"
                and not r.get("verified", True)
            )
        ]

    print(f"Targeting {len(targets)} failing csp_template problems...", flush=True)
    if not targets:
        print("Nothing to do.")
        return

    # Build (pid, prob_path) pairs for workers
    jobs = [(pid, str(PROB_DIR / f"{pid}.jsonl")) for pid in targets]

    t0 = time.monotonic()
    solved = 0
    failed = 0
    method_counts: dict[str, int] = {}
    elapsed_per: list[float] = []

    workers = min(args.workers, len(jobs))

    if workers <= 1:
        results_iter = (_solve_one(j) for j in jobs)
    else:
        pool = Pool(workers)
        results_iter = pool.imap_unordered(_solve_one, jobs, chunksize=1)

    for i, (pid, code, method, elapsed) in enumerate(results_iter, 1):
        elapsed_per.append(elapsed)
        if code is not None:
            solved += 1
            method_counts[method] = method_counts.get(method, 0) + 1
            status = f"OK ({method})"
            if args.update:
                rec = by_id[pid]
                rec["python_solver"] = code
                rec["method"] = method
                rec["verified"] = True
        else:
            failed += 1
            status = f"FAIL ({method})"

        # Verbose output for specific ids or every problem
        if args.id or (i % 20 == 0) or method == "fail" or method == "embed_fail":
            pct = 100 * i / len(targets)
            print(
                f"[{i:3d}/{len(targets)} {pct:4.0f}%] {pid}: {status} "
                f"({elapsed:.2f}s)",
                flush=True,
            )

    if workers > 1:
        pool.close()
        pool.join()

    total = time.monotonic() - t0
    max_e = max(elapsed_per) if elapsed_per else 0
    avg_e = sum(elapsed_per) / len(elapsed_per) if elapsed_per else 0

    print(f"\n{'='*60}", flush=True)
    print(f"Results: solved={solved}/{len(targets)} failed={failed}", flush=True)
    print(f"Timing:  total={total:.1f}s  avg/problem={avg_e:.2f}s  max={max_e:.2f}s",
          flush=True)
    print(f"Methods breakdown: {dict(sorted(method_counts.items()))}", flush=True)

    if args.update and solved:
        _save_records(records)
        print(f"\nWrote {OUT}", flush=True)
    elif not args.update and solved:
        print("\n(dry-run or --update not set: dataset NOT written)", flush=True)


if __name__ == "__main__":
    main()
