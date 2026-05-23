"""Independent solver for cryptarithm_deduce 5a3eaf6f.

Infers (bijection, per-op transform) from examples by numpy-vectorized
brute force over P(10, k) permutations, then applies to the question.

Shape: 5-char input "LV op RV" (2+1+2). Result is decoded number, possibly
prefixed by the op char itself (sign marker for that op family).
"""
from __future__ import annotations

import itertools
import math

import numpy as np


# Per-op candidate transforms (curated; vectorized for numpy int64 arrays).
_OPS = [
    ("add",           lambda a, b: a + b),
    ("sub",           lambda a, b: a - b),
    ("abs_diff",      lambda a, b: np.abs(a - b)),
    ("mul",           lambda a, b: a * b),
    ("xor",           lambda a, b: a ^ b),
    ("b_minus_a",     lambda a, b: b - a),
    ("bitwise_or",    lambda a, b: a | b),
    ("bitwise_and",   lambda a, b: a & b),
    ("max",           lambda a, b: np.maximum(a, b)),
    ("min",           lambda a, b: np.minimum(a, b)),
    ("a_plus_2b",     lambda a, b: a + 2 * b),
    ("2a_plus_b",     lambda a, b: 2 * a + b),
    ("a2_plus_b2",    lambda a, b: a * a + b * b),
    ("a2_minus_b2",   lambda a, b: a * a - b * b),
    ("sum_sq",        lambda a, b: (a + b) ** 2),
    ("diff_sq",       lambda a, b: (a - b) ** 2),
    ("concat_ab",     lambda a, b: a * 100 + b),
    ("concat_ba",     lambda a, b: b * 100 + a),
    ("mul_plus_sum",  lambda a, b: a * b + a + b),
    ("ab_m100",       lambda a, b: (a * b) % 100),
    ("max_minus_min", lambda a, b: np.maximum(a, b) - np.minimum(a, b)),
    ("cross_mul",     lambda a, b: (a // 10) * (b // 10) + (a % 10) * (b % 10)),
]


def solve(question: str, examples: list) -> str:
    # ---------- Parse examples ------------------------------------------
    groups: dict = {}
    for e in examples:
        iv = str(e["input_value"])
        ov = str(e["output_value"])
        if len(iv) != 5:
            continue
        lv, op, rv = iv[0:2], iv[2], iv[3:5]
        groups.setdefault(op, []).append((lv, rv, ov))

    q_lv, q_op, q_rv = question[0:2], question[2], question[3:5]

    # ---------- Identify sign chars + value chars ------------------------
    operand_chars: set = set()
    for op, gs in groups.items():
        for lv, rv, _ in gs:
            operand_chars |= set(lv) | set(rv)
    operand_chars |= set(q_lv) | set(q_rv)

    sign_chars: dict = {}
    for op, gs in groups.items():
        if op in operand_chars:
            continue
        if gs and all(ov.startswith(op) for _, _, ov in gs):
            sign_chars[op] = op

    value_chars: set = set(operand_chars)
    for op, gs in groups.items():
        for lv, rv, ov in gs:
            body = ov[1:] if sign_chars.get(op) else ov
            value_chars |= set(body)
    value_chars |= set(q_lv) | set(q_rv)

    chars = sorted(value_chars)
    if len(chars) > 10:
        return ""
    char_to_idx = {c: i for i, c in enumerate(chars)}
    k = len(chars)

    # ---------- Build vectorized perm array ------------------------------
    perms = np.fromiter(
        (d for p in itertools.permutations(range(10), k) for d in p),
        dtype=np.int8,
        count=math.factorial(10) // math.factorial(10 - k) * k,
    ).reshape(-1, k)
    n_perms = len(perms)

    def _to_idx(s: str) -> np.ndarray:
        return np.array([char_to_idx[c] for c in s], dtype=np.int32)

    # Pre-compute lv_num/rv_num/body decode tables per example -- since the
    # decode of any pair only depends on the perm, we can compute the
    # body-expected and lv/rv-int columns per example once.
    op_set = set(groups.keys()) | {q_op}

    # For each (lv, rv, body) tuple, pre-extract index arrays.
    # We re-compute lv_num/rv_num per op_fn (but caching helps too).
    # Cache lv_num/rv_num for unique (lv, rv) pairs.
    pair_cache: dict = {}

    def get_pair_nums(pair_chars: str):
        if pair_chars in pair_cache:
            return pair_cache[pair_chars]
        idx = _to_idx(pair_chars)
        d = perms[:, idx].astype(np.int64)
        num = d[:, 0] * 10 + d[:, 1]
        pair_cache[pair_chars] = num
        return num

    body_cache: dict = {}

    def get_body_expected(body_chars: str):
        if body_chars in body_cache:
            return body_cache[body_chars]
        idx = _to_idx(body_chars)
        bdig = perms[:, idx].astype(np.int64)
        expected = np.zeros(n_perms, dtype=np.int64)
        for kk in range(len(body_chars)):
            expected = expected * 10 + bdig[:, kk]
        body_cache[body_chars] = expected
        return expected

    def check_op_mask(op_fn, gs_cleaned):
        ok = np.ones(n_perms, dtype=bool)
        for lv, rv, body in gs_cleaned:
            lv_num = get_pair_nums(lv)
            rv_num = get_pair_nums(rv)
            try:
                raw = op_fn(lv_num, rv_num)
            except Exception:
                return np.zeros(n_perms, dtype=bool)
            raw = np.asarray(raw, dtype=np.int64)
            expected = get_body_expected(body)
            rlen = len(body)
            match = (raw == expected) & (raw >= 0)
            if rlen == 1:
                match &= (raw < 10)
            elif rlen == 2:
                match &= (raw >= 10) & (raw < 100)
            elif rlen == 3:
                match &= (raw >= 100) & (raw < 1000)
            elif rlen == 4:
                match &= (raw >= 1000) & (raw < 10000)
            else:
                match &= (raw == expected)
            ok &= match
            if not ok.any():
                return ok
        return ok

    # ---------- Per-op candidates ----------------------------------------
    op_candidates: dict = {}
    for op in op_set:
        gs = groups.get(op, [])
        cleaned = []
        for lv, rv, ov in gs:
            body = ov[1:] if sign_chars.get(op) else ov
            cleaned.append((lv, rv, body))
        if not cleaned:
            op_candidates[op] = None
            continue
        cands = []
        for name, fn in _OPS:
            m = check_op_mask(fn, cleaned)
            if m.any():
                cands.append((name, m))
        op_candidates[op] = cands

    ops_with_ex = [op for op in op_set if op_candidates.get(op)]
    if not ops_with_ex:
        return ""

    # Order ops by min candidate count (tightest first) to prune fast.
    ops_with_ex.sort(key=lambda o: min(int(m.sum()) for _, m in op_candidates[o]))

    # ---------- DFS intersect across ops ---------------------------------
    found = {"bij": None, "ops": {}}

    def dfs(i, inter_mask, op_choice):
        if found["bij"] is not None:
            return
        if i == len(ops_with_ex):
            idxs = np.where(inter_mask)[0]
            if len(idxs):
                found["bij"] = perms[idxs[0]]
                found["ops"] = dict(op_choice)
            return
        op_i = ops_with_ex[i]
        for name, mask in op_candidates[op_i]:
            new_mask = mask if inter_mask is None else (inter_mask & mask)
            if not new_mask.any():
                continue
            op_choice[op_i] = name
            dfs(i + 1, new_mask, op_choice)
            if found["bij"] is not None:
                return
            del op_choice[op_i]

    dfs(0, None, {})

    if found["bij"] is None or q_op not in found["ops"]:
        return ""

    bij = {chars[i]: int(found["bij"][i]) for i in range(k)}
    inv = {v: c for c, v in bij.items()}
    op_name = found["ops"][q_op]
    op_fn = dict(_OPS)[op_name]

    lv_n = bij[q_lv[0]] * 10 + bij[q_lv[1]]
    rv_n = bij[q_rv[0]] * 10 + bij[q_rv[1]]
    raw = int(np.asarray(op_fn(np.int64(lv_n), np.int64(rv_n))))
    if raw < 0:
        return ""

    s = str(raw)
    body = "".join(inv.get(int(c), "?") for c in s)
    prefix = q_op if sign_chars.get(q_op) else ""
    return prefix + body
