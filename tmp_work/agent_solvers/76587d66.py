"""Solver for cryptarithm_deduce problem 76587d66.

Each symbol maps to a distinct digit 0..9 (bijection). Expressions are
`AB op CD` and the result encodes a number under the same bijection.
For each operator the configuration is (transform_flags, op_kind) where:
  - transform = (reverse_lhs, reverse_rhs, reverse_result) booleans
  - op_kind ∈ {add, sub, abs_diff, mul, cross_mul, cross_mul_r, ...}

We discover the bijection + per-op config by NumPy-vectorized brute force
over permutations of {0..9}, restricted to the chars appearing in the
training examples. No example or external lookup is used.
"""
from __future__ import annotations
import itertools
import numpy as np


# --- Vectorized scalar ops on numpy int arrays ----------------------------
def _np_ops():
    ops = [
        ('add',          lambda a, b: a + b),
        ('sub',          lambda a, b: a - b),
        ('abs_diff',     lambda a, b: np.abs(a - b)),
        ('mul',          lambda a, b: a * b),
        ('xor',          lambda a, b: a ^ b),
        ('dbl_sum',      lambda a, b: 2 * (a + b)),
        ('b_minus_a',    lambda a, b: b - a),
        ('bitwise_or',   lambda a, b: a | b),
        ('bitwise_and',  lambda a, b: a & b),
        ('avg_floor',    lambda a, b: (a + b) // 2),
        ('mod',          lambda a, b: np.where(b != 0, a % np.where(b != 0, b, 1), -1)),
        ('b_mod_a',      lambda a, b: np.where(a != 0, b % np.where(a != 0, a, 1), -1)),
        ('floordiv',     lambda a, b: np.where(b != 0, a // np.where(b != 0, b, 1), -1)),
        ('b_floordiv_a', lambda a, b: np.where(a != 0, b // np.where(a != 0, a, 1), -1)),
        ('pow2_a',       lambda a, b: a * a),
        ('pow2_b',       lambda a, b: b * b),
        ('cross_mul',    lambda a, b: (a // 10) * (b // 10) + (a % 10) * (b % 10)),
        ('cross_mul_r',  lambda a, b: (a // 10) * (b % 10) + (a % 10) * (b // 10)),
        ('det',          lambda a, b: (a // 10) * (b % 10) - (a % 10) * (b // 10)),
        ('abs_det',      lambda a, b: np.abs((a // 10) * (b % 10) - (a % 10) * (b // 10))),
        ('dig_add_m10',  lambda a, b: ((a // 10 + b // 10) % 10) * 10 + (a % 10 + b % 10) % 10),
        ('dig_sub_m10',  lambda a, b: ((a // 10 - b // 10) % 10) * 10 + (a % 10 - b % 10) % 10),
        ('dig_abs_diff', lambda a, b: np.abs(a // 10 - b // 10) * 10 + np.abs(a % 10 - b % 10)),
        ('dig_sum_sum',  lambda a, b: (a // 10 + a % 10) + (b // 10 + b % 10)),
        ('dig_sum_diff', lambda a, b: (a // 10 + a % 10) - (b // 10 + b % 10)),
        ('dig_prod_sum', lambda a, b: (a // 10) * (a % 10) + (b // 10) * (b % 10)),
        ('dig_prod_diff', lambda a, b: (a // 10) * (a % 10) - (b // 10) * (b % 10)),
        ('dig_xor',      lambda a, b: (a // 10 ^ b // 10) * 10 + (a % 10 ^ b % 10)),
        ('dig_or',       lambda a, b: (a // 10 | b // 10) * 10 + (a % 10 | b % 10)),
        ('dig_and',      lambda a, b: (a // 10 & b // 10) * 10 + (a % 10 & b % 10)),
        ('max',          lambda a, b: np.maximum(a, b)),
        ('min',          lambda a, b: np.minimum(a, b)),
        ('a_plus_2b',    lambda a, b: a + 2 * b),
        ('2a_plus_b',    lambda a, b: 2 * a + b),
        ('a_minus_2b',   lambda a, b: a - 2 * b),
        ('2a_minus_b',   lambda a, b: 2 * a - b),
        ('b_minus_2a',   lambda a, b: b - 2 * a),
        ('2b_minus_a',   lambda a, b: 2 * b - a),
        ('ab_plus_a',    lambda a, b: a * b + a),
        ('ab_plus_b',    lambda a, b: a * b + b),
        ('ab_minus_a',   lambda a, b: a * b - a),
        ('ab_minus_b',   lambda a, b: a * b - b),
        ('a2_plus_b',    lambda a, b: a * a + b),
        ('b2_plus_a',    lambda a, b: b * b + a),
        ('a2_minus_b',   lambda a, b: a * a - b),
        ('b2_minus_a',   lambda a, b: b * b - a),
        ('a2_plus_b2',   lambda a, b: a * a + b * b),
        ('a2_minus_b2',  lambda a, b: a * a - b * b),
        ('sum_sq',       lambda a, b: (a + b) ** 2),
        ('diff_sq',      lambda a, b: (a - b) ** 2),
        ('concat_ab',    lambda a, b: a * 100 + b),
        ('concat_ba',    lambda a, b: b * 100 + a),
    ]
    return ops


NP_OPS = _np_ops()
TRANSFORMS = list(itertools.product([False, True], repeat=3))


def _parse_expr(s):
    # Inputs are exactly `AB op CD` (length 5, operator at index 2).
    # We cannot use any '+-*/' in s as the splitter — they may be cipher
    # symbols too. Position 2 is the canonical operator slot.
    if len(s) == 5:
        return s[:2], s[2], s[3:]
    # Fallback: pick the rightmost candidate that leaves 2-char operands
    for i in range(len(s) - 1, 0, -1):
        if s[i] in '+-*/' and i == len(s) // 2:
            return s[:i], s[i], s[i + 1:]
    return None


def _gen_perms_np(chars, fixed_bij):
    """All permutations of digits 0..9 over `chars` consistent with fixed_bij."""
    k = len(chars)
    c2i = {c: i for i, c in enumerate(chars)}
    fixed_in = {c: d for c, d in fixed_bij.items() if c in c2i}
    used = set(fixed_bij.values())
    free_chars = [c for c in chars if c not in fixed_in]
    free_digits = [d for d in range(10) if d not in used]
    if len(free_chars) > len(free_digits):
        return np.empty((0, k), dtype=np.int8)
    if not free_chars:
        return np.array([[fixed_in[c] for c in chars]], dtype=np.int8)
    fp = np.array(list(itertools.permutations(free_digits, len(free_chars))),
                  dtype=np.int8)
    N = fp.shape[0]
    full = np.zeros((N, k), dtype=np.int8)
    fi = 0
    for i, c in enumerate(chars):
        if c in fixed_in:
            full[:, i] = fixed_in[c]
        else:
            full[:, i] = fp[:, fi]
            fi += 1
    return full


def _check_op_vec(perms, chars, pairs, op_fn, rl, rr, rres):
    """Return boolean mask over perms: True iff (op_fn, transform) fits ALL pairs."""
    c2i = {c: i for i, c in enumerate(chars)}
    N = perms.shape[0]
    mask = np.ones(N, dtype=bool)
    for lhs, rhs, res in pairs:
        try:
            li = [c2i[c] for c in lhs]
            ri = [c2i[c] for c in rhs]
            si = [c2i[c] for c in res]
        except KeyError:
            return np.zeros(N, dtype=bool)
        ld = perms[:, li].astype(np.int64)
        rd = perms[:, ri].astype(np.int64)
        sd = perms[:, si].astype(np.int64)
        if rl:
            ld = ld[:, ::-1]
        if rr:
            rd = rd[:, ::-1]
        if rres:
            sd = sd[:, ::-1]
        lv = ld[:, 0] * 10 + ld[:, 1]
        rv = rd[:, 0] * 10 + rd[:, 1]
        try:
            raw = np.asarray(op_fn(lv, rv), dtype=np.int64)
        except Exception:
            return np.zeros(N, dtype=bool)
        rlen = sd.shape[1]
        powers = np.array([10 ** (rlen - 1 - i) for i in range(rlen)], dtype=np.int64)
        expected = (sd * powers).sum(axis=1)
        max_val = 10 ** rlen - 1
        ok = (raw >= 0) & (raw <= max_val) & (raw == expected)
        mask &= ok
        if not mask.any():
            break
    return mask


def _find_op_candidates(pairs, fixed_bij=None):
    """For one operator, return list of (bij_partial, transform, op_name)
    consistent with all pairs.
    """
    chars_set = set()
    for lhs, rhs, res in pairs:
        chars_set.update(lhs + rhs + res)
    chars = sorted(chars_set)
    perms = _gen_perms_np(chars, fixed_bij or {})
    if perms.shape[0] == 0:
        return []
    results = []
    for tr in TRANSFORMS:
        rl, rr, rres = tr
        for op_name, op_fn in NP_OPS:
            mask = _check_op_vec(perms, chars, pairs, op_fn, rl, rr, rres)
            if mask.any():
                valid = perms[mask]
                for perm in valid:
                    results.append((dict(zip(chars, perm.tolist())), tr, op_name))
                    if len(results) >= 5000:
                        return results
    return results


def _bij_compatible(b1, b2):
    for c, d in b2.items():
        if c in b1:
            if b1[c] != d:
                return False
        else:
            if d in b1.values():
                return False
    return True


def _bij_merge(b1, b2):
    out = dict(b1)
    for c, d in b2.items():
        if c not in out:
            out[c] = d
    return out


def solve(question: str, examples) -> str:
    # Parse training examples
    by_op = {}
    for e in examples:
        iv, ov = str(e['input_value']), str(e['output_value'])
        p = _parse_expr(iv)
        if p is None:
            continue
        lhs, op, rhs = p
        by_op.setdefault(op, []).append((lhs, rhs, ov))

    q_parsed = _parse_expr(question)
    if q_parsed is None:
        return ''
    q_lhs, q_op, q_rhs = q_parsed

    if not by_op:
        return ''

    # Pick seed op: FEWEST distinct chars (smallest perm space).
    # We can still rely on it constraining strongly via multiple examples.
    op_order = sorted(by_op.keys(),
                      key=lambda op: (len(set(c for l, r, o in by_op[op] for c in l + r + o)),
                                       -len(by_op[op])))
    seed_op = op_order[0]
    seed_cands = _find_op_candidates(by_op[seed_op])
    if not seed_cands:
        return ''

    # For each seed candidate, check other ops can be satisfied with constrained bij
    final_solutions = []
    for bij_seed, tr_seed, op_seed in seed_cands:
        cfg = {seed_op: (tr_seed, op_seed)}
        merged_bij = dict(bij_seed)
        ok_all = True
        for op in op_order[1:]:
            sub_cands = _find_op_candidates(by_op[op], fixed_bij=merged_bij)
            if not sub_cands:
                ok_all = False
                break
            # Pick the first compatible candidate; we'll iterate if needed
            picked = None
            for b2, tr2, n2 in sub_cands:
                if _bij_compatible(merged_bij, b2):
                    picked = (b2, tr2, n2)
                    break
            if picked is None:
                ok_all = False
                break
            b2, tr2, n2 = picked
            merged_bij = _bij_merge(merged_bij, b2)
            cfg[op] = (tr2, n2)
        if not ok_all:
            continue
        final_solutions.append((merged_bij, cfg))

    if not final_solutions:
        return ''

    # Use the first solution to compute the answer for the question
    for merged_bij, cfg in final_solutions:
        if q_op not in cfg:
            continue
        tr_q, op_name = cfg[q_op]
        rl, rr, rres = tr_q
        op_fn = dict(NP_OPS)[op_name]

        # If question has mystery operand chars (not in bij yet), enumerate
        bij = dict(merged_bij)
        used = set(bij.values())
        q_mystery = [c for c in q_lhs + q_rhs if c not in bij]
        free_digits = [d for d in range(10) if d not in used]
        if len(q_mystery) > len(free_digits):
            continue

        # Determine expected result length from training results for q_op
        train_rlens = sorted({len(o) for _, _, o in by_op.get(q_op, [])})

        for ext_perm in itertools.permutations(free_digits, len(q_mystery)) if q_mystery else [()]:
            ext_bij = dict(bij)
            ext_bij.update(zip(q_mystery, ext_perm))
            try:
                ld = [ext_bij[c] for c in q_lhs]
                rd = [ext_bij[c] for c in q_rhs]
            except KeyError:
                continue
            if rl:
                ld = ld[::-1]
            if rr:
                rd = rd[::-1]
            lv = ld[0] * 10 + ld[1]
            rv = rd[0] * 10 + rd[1]
            try:
                raw = int(op_fn(np.array([lv], dtype=np.int64),
                                np.array([rv], dtype=np.int64))[0])
            except Exception:
                continue
            if raw < 0:
                continue

            inv = {v: k for k, v in ext_bij.items()}
            # Try training rlens first, then natural length
            rlen_list = []
            for r in train_rlens:
                if r not in rlen_list:
                    rlen_list.append(r)
            nat = len(str(raw)) if raw > 0 else 1
            if nat not in rlen_list:
                rlen_list.append(nat)

            for rlen in rlen_list:
                if raw > 10 ** rlen - 1:
                    continue
                raw_s = str(raw).zfill(rlen)
                if rres:
                    raw_s = raw_s[::-1]
                try:
                    ans = ''.join(inv[int(d)] for d in raw_s)
                    return ans
                except KeyError:
                    continue
    return ''
