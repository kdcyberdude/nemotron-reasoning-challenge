"""Solver for cryptarithm_deduce 0cdb0aae.

Strategy:
- Operations may differ per example (especially for '-' op symbol).
- For Q's op_sym, find bijections where ALL same-op examples are satisfied by SAME (op, tr).
- Among those, filter by bijections that ALSO satisfy ALL other-op examples (per-example op).
- Apply Q with the found (op, tr).
"""
from __future__ import annotations
import itertools
import numpy as np


def _np_ops_local():
    ops = [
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
        ('diff_abs_sum', lambda a,b: np.abs(a-b)+a+b),
        ('max_minus_min',lambda a,b: np.maximum(a,b)-np.minimum(a,b)),
    ]
    return ops


_OPS = dict(_np_ops_local())


def solve(question: str, examples: list) -> str:
    if len(question) != 5:
        return ""

    parsed = []
    for ex in examples:
        iv = str(ex['input_value']); ov = str(ex['output_value'])
        if len(iv) != 5:
            continue
        op_sym = iv[2]
        lv = iv[0:2]
        rv = iv[3:5]
        neg = ov.startswith('-')
        body = ov[1:] if neg else ov
        parsed.append((op_sym, lv, rv, ov, body, neg))

    chars_set = set()
    for op_sym, lv, rv, ov, body, neg in parsed:
        chars_set.update(lv + rv + body)
    chars_set.update(c for c in question if c not in '+-')
    chars = sorted(chars_set)
    n = len(chars)
    if n > 10 or n < 4:
        return ""
    c2i = {c: i for i, c in enumerate(chars)}

    perms = np.array(list(itertools.permutations(range(10), n)), dtype=np.int8)

    def encode_2d(s, rev=False):
        if rev:
            s = s[::-1]
        return perms[:, c2i[s[0]]].astype(np.int64) * 10 + perms[:, c2i[s[1]]].astype(np.int64)

    def encode_body(body, rev=False):
        if rev:
            body = body[::-1]
        val = np.zeros(len(perms), dtype=np.int64)
        for c in body:
            val = val * 10 + perms[:, c2i[c]].astype(np.int64)
        return val

    # Determine input's op
    input_op = question[2]
    input_lv = question[0:2]
    input_rv = question[3:5]

    # Find input op_sym examples and other op examples
    same_op_examples = [(lv, rv, body, neg, ov) for op_sym, lv, rv, ov, body, neg in parsed if op_sym == input_op]
    other_op_examples = [(op_sym, lv, rv, body, neg, ov) for op_sym, lv, rv, ov, body, neg in parsed if op_sym != input_op]

    # Is the question itself one of the examples?
    matching_ex = None
    for op_sym, lv, rv, ov, body, neg in parsed:
        if lv + op_sym + rv == question:
            matching_ex = ov
            break
    if matching_ex is not None:
        return matching_ex

    # Step 1: Find candidate bijections where ALL same-op examples are satisfied by SAME (op, tr).
    # If none exist, fall back to per-example op.
    consistent_solutions = []  # list of (bij_idx, op_name, transform)

    for rl in (0, 1):
        for rr in (0, 1):
            for rres in (0, 1):
                # Pre-encode
                ex_data = []
                for lv, rv, body, neg, _ in same_op_examples:
                    lv_v = encode_2d(lv, rl)
                    rv_v = encode_2d(rv, rr)
                    exp = encode_body(body, rres)
                    if neg:
                        exp = -exp
                    ex_data.append((lv_v, rv_v, exp))
                for op_name, fn in _OPS.items():
                    mask = np.ones(len(perms), dtype=bool)
                    for lv_v, rv_v, exp in ex_data:
                        try:
                            pred = np.asarray(fn(lv_v, rv_v), dtype=np.int64)
                        except Exception:
                            mask = np.zeros(len(perms), dtype=bool)
                            break
                        mask &= (pred == exp)
                        if not mask.any():
                            break
                    if mask.any():
                        for bi in np.where(mask)[0]:
                            consistent_solutions.append((int(bi), op_name, (rl, rr, rres)))

    # Filter: bij must satisfy ALL other_op examples (per-example op).
    # For each candidate bij, check that each other_op example has at least one (op, tr) that works.
    final_candidates = []
    for bi, op_name, tr in consistent_solutions:
        bij = {chars[i]: int(perms[bi, i]) for i in range(n)}
        ok_all = True
        for o_op_sym, o_lv, o_rv, o_body, o_neg, _ in other_op_examples:
            found = False
            for o_rl in (0, 1):
                for o_rr in (0, 1):
                    for o_rres in (0, 1):
                        o_lv_s = o_lv[::-1] if o_rl else o_lv
                        o_rv_s = o_rv[::-1] if o_rr else o_rv
                        try:
                            o_lv_v = bij[o_lv_s[0]] * 10 + bij[o_lv_s[1]]
                            o_rv_v = bij[o_rv_s[0]] * 10 + bij[o_rv_s[1]]
                        except KeyError:
                            continue
                        o_body_s = o_body[::-1] if o_rres else o_body
                        try:
                            o_exp = 0
                            for c in o_body_s:
                                o_exp = o_exp * 10 + bij[c]
                        except KeyError:
                            continue
                        if o_neg:
                            o_exp = -o_exp
                        for o_op_name, o_fn in _OPS.items():
                            try:
                                o_pred = int(o_fn(np.int64(o_lv_v), np.int64(o_rv_v)))
                            except Exception:
                                continue
                            if o_pred == o_exp:
                                found = True
                                break
                        if found:
                            break
                    if found:
                        break
                if found:
                    break
            if not found:
                ok_all = False
                break
        if ok_all:
            final_candidates.append((bi, op_name, tr, bij))

    if not final_candidates:
        # Fall back to consistent_solutions (no filtering on other_op)
        final_candidates = [(bi, op_name, tr, {chars[i]: int(perms[bi, i]) for i in range(n)})
                            for bi, op_name, tr in consistent_solutions]

    if not final_candidates:
        return ""

    # Step 2: Compute Q answer with each candidate, scoring by '-' op coverage
    rlens = set()
    for op_sym, lv, rv, ov, body, neg in parsed:
        if op_sym == input_op:
            rlens.add(len(body))
    rlens = sorted(rlens) if rlens else [2, 3]

    # Score each candidate by how well its (op_name, tr) covers the '-' examples too.
    # We prefer candidates where the same op covers MULTIPLE other_op examples.
    # If a candidate's (op_name, tr) covers k other_op examples, weight it 2^k.

    ans_counter = {}
    for bi, op_name, tr, bij in final_candidates:
        inv = {v: c for c, v in bij.items()}
        rl, rr, rres = tr
        fn = _OPS[op_name]

        # Score: how many other_op examples are also satisfied by this exact (op_name, tr)?
        coverage = 0
        for o_op_sym, o_lv, o_rv, o_body, o_neg, _ in other_op_examples:
            o_lv_s = o_lv[::-1] if rl else o_lv
            o_rv_s = o_rv[::-1] if rr else o_rv
            try:
                o_lv_v = bij[o_lv_s[0]] * 10 + bij[o_lv_s[1]]
                o_rv_v = bij[o_rv_s[0]] * 10 + bij[o_rv_s[1]]
            except KeyError:
                continue
            o_body_s = o_body[::-1] if rres else o_body
            try:
                o_exp = 0
                for c in o_body_s:
                    o_exp = o_exp * 10 + bij[c]
            except KeyError:
                continue
            if o_neg:
                o_exp = -o_exp
            try:
                o_pred = int(fn(np.int64(o_lv_v), np.int64(o_rv_v)))
            except Exception:
                continue
            if o_pred == o_exp:
                coverage += 1

        weight = 1 + coverage * 10  # prefer candidates with high other_op coverage

        lv_s = input_lv[::-1] if rl else input_lv
        rv_s = input_rv[::-1] if rr else input_rv
        try:
            lv_v = bij[lv_s[0]] * 10 + bij[lv_s[1]]
            rv_v = bij[rv_s[0]] * 10 + bij[rv_s[1]]
        except KeyError:
            continue
        try:
            pred = int(fn(np.int64(lv_v), np.int64(rv_v)))
        except Exception:
            continue
        neg_p = pred < 0
        val = abs(pred)

        for rlen in rlens:
            if val > 0 and len(str(val)) > rlen:
                continue
            s = str(val).zfill(rlen) if val > 0 else '0' * rlen
            if rres:
                s = s[::-1]
            try:
                decoded = ''.join(inv[int(d)] for d in s)
            except KeyError:
                continue
            if neg_p:
                decoded = '-' + decoded
            ans_counter[decoded] = ans_counter.get(decoded, 0) + weight

        # natural length
        nat_len = len(str(val)) if val > 0 else 1
        if nat_len not in rlens:
            s = str(val) if val > 0 else '0'
            if rres:
                s = s[::-1]
            try:
                decoded = ''.join(inv[int(d)] for d in s)
                if neg_p:
                    decoded = '-' + decoded
                ans_counter[decoded] = ans_counter.get(decoded, 0) + weight
            except KeyError:
                pass

    if not ans_counter:
        return ""
    return max(ans_counter.items(), key=lambda x: x[1])[0]
