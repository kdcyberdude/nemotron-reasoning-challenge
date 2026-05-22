#!/usr/bin/env python3
"""
Solver: cryptarithm_deduce CSP category
=========================================
Each problem provides training examples of the form:
    LLoPP = RESULT
where LL = 2-char left operand, o = 1-char operator, PP = 2-char right operand.
Characters are symbols drawn from an unknown bijection to digits 0-9. The task
is to find that bijection and the arithmetic rule for each operator, then apply
them to answer the question.

Algorithm (four phases):
  1. Concat detection — if result == LV+RV (or RV+LV) for all examples, the
     operator is plain concatenation; handled directly without a bijection.
  2. Sign detection — operator chars appearing as prefix (result[0]==op) or
     suffix (result[-1]==op) in training results indicate negative-result
     encoding; they are NOT digit chars and are stripped before bijection work.
  3. Cross-merge — enumerate all (transform, arithmetic-op) configurations per
     operator, build valid partial bijections per training example, then
     intersect across operators to find globally consistent (cfg, bijection)
     pairs.  Operations are pre-filtered by the result lengths observed for
     each operator; transforms are tried in preference order (no-reversal first).
  4. Consensus vote — collect the question answer from EVERY valid candidate;
     return the most-frequent answer.  When tied, prefer answers whose length
     matches training results for the question operator.

Training-data priors (global, not per-problem):
  - Transform order: (F,F,F) > (T,T,T) > others
  - Single-operand ops (pow2_a, pow2_b) are penalised in scoring
  - Result-length feasibility table pre-computed from full 0-99 range
"""
from __future__ import annotations

from collections import Counter

# ── Re-use core helpers from the shared cryptarithm module ──────────────────
from nemotron_data.solvers.cryptarithm import (
    _CRYPTO_OPS, _TRANSFORMS, _OPS_DICT,
    _dec, _enc, _merge,
    _enum_partials, _build_entries, _run_merge,
    _extend_bijection,
    _MAX_GLOBAL,
)

# ── Preferred transform order (no-reversal first) ───────────────────────────
_PREF_TRANSFORMS = [
    (False, False, False),
    (True,  True,  True),
    (False, False, True),
    (True,  False, False),
    (False, True,  False),
    (True,  True,  False),
    (False, True,  True),
    (True,  False, True),
]

# ── Pre-compute which result lengths each operation can produce ──────────────
# for 2-digit operands (values 0-99).  Used to filter candidates per operator.
_OP_FEASIBLE_LENS: dict[str, frozenset[int]] = {}

def _compute_feasible_lens() -> None:
    for op_name, op_fn in _CRYPTO_OPS:
        lens: set[int] = set()
        for a in range(100):
            for b in range(1 if op_name in ("mod", "floordiv", "b_mod_a") else 0, 100):
                try:
                    r = op_fn(a, b)
                    if r is not None and r >= 0:
                        lens.add(len(str(r)))
                except Exception:
                    pass
        _OP_FEASIBLE_LENS[op_name] = frozenset(lens)

_compute_feasible_lens()

# Single-operand operations that ignore one argument — penalise in scoring
_SINGLE_OPERAND_OPS = frozenset({"pow2_a", "pow2_b"})

# Operation tier bonuses: basic arithmetic ops are more likely to be the true op
_OP_TIER_BONUS: dict[str, int] = {
    "add": 30, "sub": 30, "b_minus_a": 30, "abs_diff": 25, "mul": 25,
    "floordiv": 15, "mod": 15, "b_mod_a": 10,
    "dbl_sum": 5, "xor": 5, "avg_floor": 5,
    # single-use digit ops get a mild penalty
    "dig_xor": -5, "dig_or": -5, "dig_and": -5,
    "gcd": -5, "prod_digits": -5, "bitwise_and": -5, "bitwise_or": -5,
}


# ── Suffix-sign encoder (new) ────────────────────────────────────────────────

def _enc_suffix(v: int | None, inv: dict, length: int, rev: bool,
                sign: str) -> str | None:
    """Encode negative value as <magnitude_symbols><sign_char> (suffix sign)."""
    if v is None or v >= 0:
        return None
    if length < 2:
        return None
    pos = _enc(abs(v), inv, length - 1, rev)
    if pos is not None:
        return pos + sign
    return None


# ── Cross-merge variant with result-length filtering ────────────────────────

def _build_entries_filtered(pairs: list, sign: str | None,
                            suffix_sign: str | None,
                            allowed_lens: frozenset[int]) -> list[tuple[tuple, dict]]:
    """
    Like _build_entries but only try ops whose feasible lens overlap with
    allowed_lens, and use the preferred transform order.
    """
    entries: list[tuple[tuple, dict]] = []
    for rl, rr, rres in _PREF_TRANSFORMS:
        for op_name, _ in _CRYPTO_OPS:
            # Skip if this op cannot produce results of the right length
            if allowed_lens and not (_OP_FEASIBLE_LENS.get(op_name, frozenset()) & allowed_lens):
                continue
            candidates: list[dict] = [{}]
            failed = False
            for lv, rv, res in pairs:
                # Handle suffix-sign in training results
                effective_res = res
                effective_sign = sign
                if suffix_sign and res and res[-1] == suffix_sign and len(res) > 1:
                    # Suffix sign: treat as negative, magnitude = res[:-1]
                    effective_res = suffix_sign + res[:-1]  # convert to prefix for _enum_partials
                    effective_sign = suffix_sign
                ex_parts = _enum_partials(lv, rv, effective_res, effective_sign,
                                          op_name, rl, rr, rres)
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


def _cross_merge_filtered(arith_by_op: dict, sign_chars: dict,
                           suffix_sign_chars: dict,
                           op_allowed_lens: dict,
                           q_op: str) -> list[tuple[dict, dict]]:
    """
    Cross-merge with result-length filtering and preferred transform ordering.
    Falls back gracefully when a non-q_op operator has no valid entries.
    """
    op_entries: dict = {}
    for op, pairs in arith_by_op.items():
        sign = sign_chars.get(op)
        suffix_sign = suffix_sign_chars.get(op)
        allowed = op_allowed_lens.get(op, frozenset())
        entries = _build_entries_filtered(pairs, sign, suffix_sign, allowed)
        if not entries:
            # Try without length filter as fallback
            entries = _build_entries_filtered(pairs, sign, suffix_sign, frozenset())
        if not entries:
            if op == q_op:
                return []
            continue
        op_entries[op] = entries

    if not op_entries:
        return []

    ops = sorted(op_entries.keys(), key=lambda op: len(op_entries[op]))

    global_cands, failed_op = _run_merge(op_entries, ops, q_op)
    if global_cands:
        return global_cands

    # Retry excluding the failing operator (if not q_op)
    non_q_ops = [op for op in ops if op != q_op]
    if failed_op is not None and failed_op != q_op:
        retry_ops = [op for op in ops if op != failed_op]
        if retry_ops:
            cands, _ = _run_merge(op_entries, retry_ops, q_op)
            if cands:
                return cands
        # Exhaustive single-exclusion search
        for exclude_op in non_q_ops:
            if exclude_op == failed_op:
                continue
            retry_ops2 = [op for op in ops if op != exclude_op]
            if retry_ops2:
                cands, _ = _run_merge(op_entries, retry_ops2, q_op)
                if cands:
                    return cands

    # Two-exclusion retry: drop any pair of non-q_op operators
    if len(non_q_ops) >= 2:
        for i in range(len(non_q_ops)):
            for j in range(i + 1, len(non_q_ops)):
                keep = [op for op in ops if op not in (non_q_ops[i], non_q_ops[j])]
                if q_op in keep and keep:
                    cands, _ = _run_merge(op_entries, keep, q_op)
                    if cands:
                        return cands

    # Last resort: use only q_op entries, ignoring all other operator constraints.
    # This fires when no combination of ops produces a consistent cross-merge,
    # which typically means a non-q_op operator's training is incompatible with
    # q_op's training.  Using q_op alone is underdetermined but allows an answer.
    if q_op in op_entries and len(ops) > 1:
        cands, _ = _run_merge({q_op: op_entries[q_op]}, [q_op], q_op)
        if cands:
            return cands

    return []


# ── Answer scoring / consensus ───────────────────────────────────────────────

def _score_candidate(op_cfgs: dict, q_op: str) -> int:
    """
    Score a candidate configuration; higher = more preferred.
    Penalise single-operand ops and non-(F,F,F) transforms.
    Prefer basic arithmetic ops (add, sub, mul, abs_diff) via tier bonus.
    """
    score = 0
    for op, cfg in op_cfgs.items():
        rl, rr, rres, op_name = cfg
        # Prefer no-reversal transform
        if not rl and not rr and not rres:
            score += 10
        elif rl and rr and rres:
            score += 5
        # Penalise single-operand ops
        if op_name in _SINGLE_OPERAND_OPS:
            score -= 20
        # Operation tier bonus
        score += _OP_TIER_BONUS.get(op_name, 0)
        # Prefer question-operator's transform to be no-reversal
        if op == q_op and not rl and not rr and not rres:
            score += 15
    return score


def _collect_answers(global_cands: list, arith_by_op: dict,
                     sign_chars: dict, suffix_sign_chars: dict,
                     operand_chars: set,
                     q_lv: str, q_op: str, q_rv: str,
                     seen_lens: list) -> list[tuple[str, int]]:
    """
    For every valid (op_cfg, bijection) candidate, compute the question answer.
    Returns a list of (answer, score) pairs (score from _score_candidate).
    """
    q_sign = sign_chars.get(q_op)
    q_suffix = suffix_sign_chars.get(q_op)
    # Also try the operator itself as a potential sign if not already
    q_extra = q_op if q_op not in operand_chars else None
    all_lens = list(dict.fromkeys(seen_lens + [4, 3, 2, 1]))

    results: list[tuple[str, int]] = []

    for op_cfgs, sol in global_cands:
        if q_op not in op_cfgs:
            continue
        score = _score_candidate(op_cfgs, q_op)
        rl, rr, rres, op_name = op_cfgs[q_op]

        # Boost candidates whose bijection already covers all question chars.
        # These are more constrained (the answer is fully determined by training)
        # and should be weighted higher than bijections requiring random extension.
        n_new = sum(1 for c in dict.fromkeys(q_lv + q_rv) if c not in sol)
        score += (2 - n_new) * 20   # +40 for 0 new, +20 for 1 new, 0 for 2 new

        for ext_sol in _extend_bijection(sol, q_lv + q_rv):
            ext_inv = {v: k for k, v in ext_sol.items()}
            lv_v = _dec(q_lv, ext_sol, rl)
            rv_v = _dec(q_rv, ext_sol, rr)
            if lv_v is None or rv_v is None:
                continue
            raw = _OPS_DICT[op_name](lv_v, rv_v)
            if raw is None:
                continue

            # Build rlen list with natural rlen first to avoid spurious
            # zero-padded answers (e.g. training shows 4-char results but
            # question naturally produces a 3-char answer).
            nat_rlen = len(str(abs(raw))) if raw != 0 else 1
            q_rlens = [nat_rlen] + [r for r in all_lens if r != nat_rlen]

            found = False
            # Standard positive encoding
            for sign_try in [q_sign, None]:
                for rlen in q_rlens:
                    out = _enc(raw, ext_inv, rlen, rres, sign_try)
                    if out:
                        results.append((out, score))
                        found = True
                        break
                if found:
                    break

            if not found:
                # Try suffix sign for negative raw values
                for suffix_try in filter(None, [q_suffix, q_extra]):
                    for rlen in q_rlens:
                        out = _enc_suffix(raw, ext_inv, rlen, rres, suffix_try)
                        if out:
                            results.append((out, score))
                            found = True
                            break
                    if found:
                        break

            if not found and q_extra is not None and raw is not None and raw < 0:
                # Last resort: try operator char as prefix sign (answer uses prefix
                # sign convention not seen in training)
                for rlen in q_rlens:
                    out = _enc(raw, ext_inv, rlen, rres, q_extra)
                    if out:
                        results.append((out, score))
                        found = True
                        break

    return results


# ── Main entry point ──────────────────────────────────────────────────────────

def solve(question: str, examples: list) -> str:
    """
    Derive bijection + arithmetic rules from training examples; answer question.
    Uses consensus voting over all valid bijection candidates.
    """
    if len(question) != 5:
        return ""

    # Fast path: question appears in training
    for e in examples:
        if str(e["input_value"]) == question:
            return str(e["output_value"])

    q_lv, q_op, q_rv = question[0:2], question[2], question[3:5]

    # ── Phase 1: Parse ────────────────────────────────────────────────────────
    by_op: dict = {}
    for e in examples:
        iv, ov = str(e["input_value"]), str(e["output_value"])
        if len(iv) == 5:
            by_op.setdefault(iv[2], []).append((iv[0:2], iv[3:5], ov))

    # ── Phase 2: Concat detection ─────────────────────────────────────────────
    concat_dirs: dict = {}
    for op, pairs in by_op.items():
        if all(ov == lv + rv for lv, rv, ov in pairs):
            concat_dirs[op] = "fwd"
        elif all(ov == rv + lv and lv != rv for lv, rv, ov in pairs):
            concat_dirs[op] = "rev"

    if q_op in concat_dirs:
        return (q_lv + q_rv) if concat_dirs[q_op] == "fwd" else (q_rv + q_lv)

    arith_by_op = {op: ps for op, ps in by_op.items() if op not in concat_dirs}
    if not arith_by_op:
        return q_lv + q_rv  # all ops are concat

    # Build flat tuple list for convenience
    tuples = [(lv, op, rv, res)
              for op, pairs in arith_by_op.items()
              for lv, rv, res in pairs]

    # ── Phase 3: Sign detection (prefix AND suffix) ───────────────────────────
    operand_chars: set = set()
    for lv, op, rv, _ in tuples:
        operand_chars.update(lv + rv)

    prefix_sign_chars: dict = {}
    suffix_sign_chars: dict = {}
    for lv, op, rv, res in tuples:
        if op in operand_chars:
            continue  # operator also a digit — cannot be sign
        if res and res[0] == op:
            prefix_sign_chars[op] = op
        if res and len(res) > 1 and res[-1] == op:
            suffix_sign_chars[op] = op

    sign_chars = dict(prefix_sign_chars)  # primary sign dict (prefix) for encoding

    # ── Phase 4: Collect digit chars ─────────────────────────────────────────
    all_chars: set = set(q_lv + q_rv)
    for lv, op, rv, res in tuples:
        body = res
        if res:
            if op in prefix_sign_chars and res[0] == op:
                body = res[1:]
            elif op in suffix_sign_chars and res[-1] == op and len(res) > 1:
                body = res[:-1]
        all_chars.update(lv + rv + body)

    if len(all_chars) > 10:
        return ""

    # ── Phase 5: Result-length feasibility per operator ──────────────────────
    op_allowed_lens: dict = {}
    for op, pairs in arith_by_op.items():
        raw_lens: set[int] = set()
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

    # ── Phase 6: Find all valid (op_cfg, bijection) pairs ────────────────────
    global_cands = _cross_merge_filtered(
        arith_by_op, sign_chars, suffix_sign_chars, op_allowed_lens, q_op
    )

    if not global_cands:
        # Final fallback: concat of question operands
        if q_op not in arith_by_op:
            return q_lv + q_rv
        return ""

    # ── Phase 7: Collect all question answers and vote ────────────────────────
    seen_lens = sorted(
        {len(res) for op, pairs in arith_by_op.items() if op == q_op
         for lv, rv, res in pairs},
        reverse=True,
    ) or [2]
    training_lens = frozenset(seen_lens)

    raw_results = _collect_answers(
        global_cands, arith_by_op, sign_chars, suffix_sign_chars,
        operand_chars, q_lv, q_op, q_rv, seen_lens
    )

    if not raw_results:
        if q_op not in arith_by_op:
            return q_lv + q_rv
        return ""

    # Weighted voting: aggregate score per answer
    answer_scores: dict[str, int] = {}
    for ans, score in raw_results:
        answer_scores[ans] = answer_scores.get(ans, 0) + score + 1  # +1 = one vote

    # Soft length preference: give a 15% bonus to answers whose length matches
    # training results, without hard-excluding non-matching lengths.
    # The boost is small enough that answers scoring ≥20% higher still win
    # (preserves the 0e375364-type gain from removing the hard filter).
    pool = {a: s * 1.15 if len(a) in training_lens else s
            for a, s in answer_scores.items()}
    if not pool:
        return ""

    return max(pool, key=lambda a: pool[a])
