#!/usr/bin/env python3
"""
Solver: equation_numeric_deduce and equation_numeric_guess categories
======================================================================
Each problem provides examples of the form "A op B = result" where op is a
custom operator with a fixed (but unknown) meaning within the problem.  The
task is to find f(A, B) for the question "A op B = ?".

Problem structure:
  - input_value:  "A op B"   (e.g. "37+52", "78*23")
  - output_value: result string (e.g. "89", "+17", "17+", "042")
  - Operands A, B are decimal digit strings (usually 2 digits).
  - op is a single non-digit, non-space character.
  - Results may carry decoration: the op character prepended or appended
    as a sign indicator for negative results, or no decoration at all.

Categories:
  equation_numeric_deduce — Question op appears in at least one example.
  equation_numeric_guess  — Question op is new (unseen in examples).
                            Solved by finding a single formula consistent
                            across ALL example operators, then applying it.

Algorithm:
  Step 1  Parse examples into {op → [(sa, sb, output), ...]} groups.
  Step 2  For each op group, collect ALL valid (rev_ops, rev_res, fmt, formula)
          configs (two passes: baseline candidates first, then extended).
  Step 3  Cross-operator majority vote: operators whose training data pins
          (rev_ops, rev_res) to a single unique pair each cast one vote.
          The majority pair is the canonical encoding for the problem.
  Step 4  For each operator, prefer the config matching the majority pair.
          Fall back to the first valid config if no majority match exists.
  Step 5  Apply config to question; apply format decoration.

Format decoration rules:
  neg_prefix: when result starts with "-", return q_op + result[1:]
  neg_suffix:  when result starts with "-", return result[1:] + q_op
  num:         return result as-is; if negative and no format hint, fall back
               to the global decoration convention inferred from other ops.
"""
from __future__ import annotations


def solve(question: str, examples: list) -> str:
    import re as _re
    from collections import Counter as _Counter
    _EXPR_RE = _re.compile(r"^(\d+)([^\d\s])(\d+)$")
    q = str(question).strip()

    # ── Candidate formula table ───────────────────────────────────────────
    def _cands(a, b, sa, sb):
        out = [
            ("concat",       sa + sb),
            ("rconcat",      sb + sa),
            ("add",          str(a + b)),
            ("sub_ab",       str(a - b)),
            ("abs_diff",     str(abs(a - b))),
            ("neg_abs_diff", str(-abs(a - b))),
            ("sub_ba",       str(b - a)),
            ("mul",          str(a * b)),
            ("mul_p1",       str(a * b + 1)),
            ("mul_m1",       str(a * b - 1)),
            ("add_p1",       str(a + b + 1)),
            ("add_m1",       str(a + b - 1)),
            ("sub_ab_p1",    str(a - b + 1)),
            ("sub_ab_m1",    str(a - b - 1)),
            ("neg_add",      str(-(a + b))),
            ("neg_mul",      str(-(a * b))),
            ("concat_int",   str(int(sa + sb))),
            ("rconcat_int",  str(int(sb + sa))),
        ]
        if a != 0 and b != 0:
            out.append(("min_mod", str(min(a % b, b % a))))
        if b != 0:
            out += [("fdiv_ab", str(a // b)), ("mod_ab", str(a % b))]
        if a != 0:
            out += [("fdiv_ba", str(b // a)), ("mod_ba", str(b % a))]
        if len(sa) == 2 and len(sb) == 2:
            d1, d2, d3, d4 = int(sa[0]), int(sa[1]), int(sb[0]), int(sb[1])
            out += [
                ("d_abs_diff",  str(abs(d1 - d3)) + str(abs(d2 - d4))),
                ("d_add_m10",   str((d1 + d3) % 10) + str((d2 + d4) % 10)),
                ("d_mul",       str(d1 * d3) + str(d2 * d4)),
                ("cross_mul",   str(d1 * d3 + d2 * d4)),
                ("cross_mul_r", str(d1 * d4 + d2 * d3)),
                ("det",         str(d1 * d4 - d2 * d3)),
                ("abs_det",     str(abs(d1 * d4 - d2 * d3))),
                ("tens_diff",   str(d1 - d3)),
                ("units_diff",  str(d2 - d4)),
                ("tens_abs",    str(abs(d1 - d3))),
                ("units_abs",   str(abs(d2 - d4))),
                ("d_sub_ab",        str(d1 - d3) + str(d2 - d4)),
                ("d_sub_ba",        str(d3 - d1) + str(d4 - d2)),
                ("tens_sub_ba",     str(d3 - d1)),
                ("units_sub_ba",    str(d4 - d2)),
                ("all_digit_sum",   str(d1 + d2 + d3 + d4)),
                ("digit_sum_a",     str(d1 + d2)),
                ("digit_sum_b",     str(d3 + d4)),
                ("digit_sum_diff",  str((d1 + d2) - (d3 + d4))),
                ("digit_sum_diff_ba",  str((d3 + d4) - (d1 + d2))),
                ("digit_sum_abs_diff", str(abs((d1 + d2) - (d3 + d4)))),
                ("digit_prod_a",    str(d1 * d2)),
                ("digit_prod_b",    str(d3 * d4)),
                ("digit_prod_sum",  str(d1 * d2 + d3 * d4)),
                ("interleave_ABAB", str(d1) + str(d3) + str(d2) + str(d4)),
                ("interleave_BABA", str(d3) + str(d1) + str(d4) + str(d2)),
                ("interleave_ABBA", str(d1) + str(d3) + str(d4) + str(d2)),
            ]
        return out

    # Baseline candidate names (original set — used in pass 1).
    _BASE_NAMES = {
        "concat", "rconcat", "add", "abs_diff", "sub_ab", "sub_ba",
        "neg_abs_diff", "mul", "mul_p1", "mul_m1", "add_p1", "add_m1",
        "sub_ab_p1", "sub_ab_m1", "neg_add", "neg_mul", "concat_int",
        "rconcat_int", "min_mod", "fdiv_ab", "mod_ab", "fdiv_ba", "mod_ba",
        "d_abs_diff", "d_add_m10", "d_mul", "cross_mul", "cross_mul_r",
        "det", "abs_det", "tens_diff", "units_diff", "tens_abs", "units_abs",
    }

    def _apply(name, a, b, sa, sb):
        return next((v for n, v in _cands(a, b, sa, sb) if n == name), None)

    def _rev(s):
        return ("-" + s[1:][::-1]) if s.startswith("-") else s[::-1]

    # ── Format detection (shared by all per-operator searches) ────────────
    def _detect_fmt(group, op_char):
        """Return (fmt, tr) where tr is the normalized group."""
        any_neg_sfx = (op_char != "-") and any(
            o.endswith("-") and len(o) > 1 for _, _, o in group
        )
        any_sfx = any(o.endswith(op_char) and len(o) > 1 for _, _, o in group)
        any_neg_pfx = (op_char != "-") and any(
            o.startswith("-") and len(o) > 1
            and not o[1:].startswith(op_char)
            for _, _, o in group
        )
        any_pfx = any(o.startswith(op_char) and len(o) > 1 for _, _, o in group)

        if any_neg_sfx:
            fmt = "neg_suffix"
            tr = [
                (a, b, "-" + o[:-1] if o.endswith("-") and len(o) > 1 else o)
                for a, b, o in group
            ]
        elif any_sfx:
            fmt = "neg_suffix"
            tr = [
                (a, b, "-" + o[: -len(op_char)]
                 if o.endswith(op_char) and len(o) > 1 else o)
                for a, b, o in group
            ]
        elif any_neg_pfx:
            fmt = "neg_prefix"
            tr = list(group)
        elif any_pfx:
            fmt = "neg_prefix"
            tr = [
                (a, b, "-" + o[len(op_char):]
                 if o.startswith(op_char) and len(o) > 1 else o)
                for a, b, o in group
            ]
        else:
            fmt = "num"
            tr = list(group)
        return fmt, tr

    # ── Config search: collect ALL valid configs for a group ──────────────
    def _find_all_cfgs(group, op_char, candidate_filter=None):
        """Return all valid (rev_ops, rev_res, fmt, op_name) configs."""
        if not group:
            return []
        fmt, tr = _detect_fmt(group, op_char)
        results = []
        seen = set()
        for rev_ops in (False, True):
            for rev_res in (False, True):
                a0, b0, _ = tr[0]
                ta0 = a0[::-1] if rev_ops else a0
                tb0 = b0[::-1] if rev_ops else b0
                try:
                    ia0, ib0 = int(ta0), int(tb0)
                except ValueError:
                    continue
                for op_name, _ in _cands(ia0, ib0, ta0, tb0):
                    if candidate_filter and not candidate_filter(op_name):
                        continue
                    key = (rev_ops, rev_res, op_name)
                    if key in seen:
                        continue
                    ok = True
                    for ax, bx, exp in tr:
                        rax = ax[::-1] if rev_ops else ax
                        rbx = bx[::-1] if rev_ops else bx
                        try:
                            raw = _apply(op_name, int(rax), int(rbx), rax, rbx)
                        except Exception:
                            ok = False
                            break
                        if raw is None:
                            ok = False
                            break
                        fin = _rev(raw) if rev_res else raw
                        if fin != exp:
                            ok = False
                            break
                    if ok:
                        results.append((rev_ops, rev_res, fmt, op_name))
                        seen.add(key)
        return results

    def _all_cfgs_for_op(group, op_char):
        """Two-pass: base candidates first, extend only if base finds nothing."""
        cfgs = _find_all_cfgs(group, op_char, lambda n: n in _BASE_NAMES)
        if not cfgs:
            cfgs = _find_all_cfgs(group, op_char, lambda n: n not in _BASE_NAMES)
        return cfgs

    # ── Parse examples by operator ────────────────────────────────────────
    by_op: dict[str, list] = {}
    for e in examples:
        iv = str(e["input_value"]).strip()
        ov = str(e["output_value"]).strip()
        mm = _EXPR_RE.fullmatch(iv)
        if not mm:
            return ""
        op = mm.group(2)
        by_op.setdefault(op, []).append((mm.group(1), mm.group(3), ov))

    # ── Parse question ────────────────────────────────────────────────────
    qm = _EXPR_RE.fullmatch(q)
    if not qm:
        return ""
    q_op, q_lv, q_rv = qm.group(2), qm.group(1), qm.group(3)

    # Global decoration hints (fallback for "num" fmt with negative results).
    global_neg_pfx = any(
        any(o.startswith(op) and len(o) > 1 for _, _, o in grp)
        for op, grp in by_op.items()
    )
    global_neg_sfx = (not global_neg_pfx) and any(
        any(o.endswith(op) and len(o) > 1 for _, _, o in grp)
        for op, grp in by_op.items()
    )

    # ── Collect all valid configs per operator ────────────────────────────
    all_op_cfgs: dict[str, list] = {}
    for op_char, group in by_op.items():
        all_op_cfgs[op_char] = _all_cfgs_for_op(group, op_char)

    # ── Problem-level always_prefix/suffix detection ──────────────────────
    # If EVERY operator's group has ALL outputs carrying that operator's char
    # as a consistent prefix (or suffix), it's truly an always_prefix/suffix
    # problem — not just a neg_prefix problem with all-negative training examples.
    # Re-derive q_op config under this interpretation if it applies.
    def _all_carry(by_op, suffix=False):
        ops = [(oc, grp) for oc, grp in by_op.items() if oc != "-" and grp]
        if not ops:
            return False
        return all(
            all((o.endswith(oc) if suffix else o.startswith(oc)) and len(o) > 1
                for _, _, o in grp)
            for oc, grp in ops
        )

    if q_op in by_op:
        if _all_carry(by_op, suffix=False):
            grp = by_op[q_op]
            ap_group = [(a, b, o[1:]) for a, b, o in grp]
            ap_raw = _find_all_cfgs(ap_group, q_op, lambda n: n in _BASE_NAMES)
            if not ap_raw:
                ap_raw = _find_all_cfgs(ap_group, q_op, lambda n: n not in _BASE_NAMES)
            ap_cfgs = [(False, False, "always_prefix", name)
                       for ro, rr, _, name in ap_raw if not ro and not rr]
            if ap_cfgs:
                all_op_cfgs[q_op] = ap_cfgs
        elif _all_carry(by_op, suffix=True):
            grp = by_op[q_op]
            as_group = [(a, b, o[:-1]) for a, b, o in grp]
            as_raw = _find_all_cfgs(as_group, q_op, lambda n: n in _BASE_NAMES)
            if not as_raw:
                as_raw = _find_all_cfgs(as_group, q_op, lambda n: n not in _BASE_NAMES)
            as_cfgs = [(False, False, "always_suffix", name)
                       for ro, rr, _, name in as_raw if not ro and not rr]
            if as_cfgs:
                all_op_cfgs[q_op] = as_cfgs

    # ── Cross-operator majority vote on (rev_ops, rev_res) ────────────────
    # Only operators whose valid configs all share one unique (rev_ops, rev_res)
    # pair cast a vote — they have enough discriminating training data.
    pair_votes: _Counter = _Counter()
    for op_char, cfgs in all_op_cfgs.items():
        if not cfgs:
            continue
        unique_pairs = set((c[0], c[1]) for c in cfgs)
        if len(unique_pairs) == 1:
            pair_votes[next(iter(unique_pairs))] += 1
        # Ambiguous ops (multiple pairs) add half a vote each — weaker signal.
        else:
            for pair in unique_pairs:
                pair_votes[pair] += 0.5

    # Break ties by preferring simpler pairs (no reversal first).
    _pair_order = {(True, True): 0, (False, True): 1, (True, False): 2, (False, False): 3}
    majority_pair = (
        max(pair_votes, key=lambda p: (pair_votes[p], -_pair_order.get(p, 99)))
        if pair_votes else None
    )

    # ── Select best config per operator ───────────────────────────────────
    def _pick_cfg(cfgs):
        """From a list of valid configs, pick the best one given majority pair."""
        if not cfgs:
            return None
        if majority_pair:
            preferred = [c for c in cfgs if (c[0], c[1]) == majority_pair]
            if preferred:
                # For neg_suffix: prefer sub_ba over neg_abs_diff.
                # neg_abs_diff is always negative so neg_abs_diff+neg_suffix = always_suffix.
                # sub_ba is conditional and more discriminating.
                neg_sfx = [c for c in preferred if c[2] == "neg_suffix"]
                if neg_sfx:
                    sub_ba_cfgs = [c for c in neg_sfx if c[3] == "sub_ba"]
                    if sub_ba_cfgs:
                        return sub_ba_cfgs[0]
                return preferred[0]
        return cfgs[0]

    op_cfg: dict[str, tuple] = {}
    for op_char, cfgs in all_op_cfgs.items():
        cfg = _pick_cfg(cfgs)
        if cfg is not None:
            op_cfg[op_char] = cfg

    # ── Guess fallback ────────────────────────────────────────────────────
    if q_op not in op_cfg:
        # Conventional-formula shortcut for standard arithmetic operators.
        # All training operators in a well-formed problem share the same
        # (rev_ops, rev_res) encoding — captured by majority_pair.  When
        # the question operator is a recognisable arithmetic symbol, apply
        # its standard meaning with that encoding.
        _CONV = {'+': 'add', '-': 'sub_ab', '*': 'mul'}
        if q_op in _CONV and majority_pair:
            _enc_rv, _enc_rr = majority_pair
            if global_neg_pfx:
                _gfmt = "neg_prefix"
            elif global_neg_sfx:
                _gfmt = "neg_suffix"
            elif _all_carry(by_op, suffix=False):
                _gfmt = "always_prefix"
            elif _all_carry(by_op, suffix=True):
                _gfmt = "always_suffix"
            else:
                _gfmt = "num"
            op_cfg[q_op] = (_enc_rv, _enc_rr, _gfmt, _CONV[q_op])
        else:
            all_group = [(a, b, o) for grp in by_op.values() for a, b, o in grp]
            cfgs = _all_cfgs_for_op(all_group, q_op)
            cfg = _pick_cfg(cfgs)
            if cfg is None:
                return ""
            op_cfg[q_op] = cfg

    # ── Apply config to question ──────────────────────────────────────────
    rev_ops, rev_res, fmt, op_name = op_cfg[q_op]
    ta = q_lv[::-1] if rev_ops else q_lv
    tb = q_rv[::-1] if rev_ops else q_rv
    raw = _apply(op_name, int(ta), int(tb), ta, tb)
    if raw is None:
        return ""
    fin = _rev(raw) if rev_res else raw

    # ── Post-hoc fix: abs_diff when training is degenerate (all A≥B) ─────────
    # When sub_ab gives a negative result but every training example for q_op
    # had A≥B (so sub_ab=abs_diff on training, indistinguishable), prefer abs_diff.
    # Only safe when majority encoding is (True,True) and op is not literal "-".
    if (op_name == "sub_ab" and fmt == "num" and fin.startswith("-")
            and not global_neg_pfx and not global_neg_sfx
            and q_op != "-"
            and q_op in by_op):
        _grp = by_op[q_op]
        _all_nonneg = True
        _abs_ok = True
        for _sx, _sy, _eo in _grp:
            _rsx = _sx[::-1] if rev_ops else _sx
            _rsy = _sy[::-1] if rev_ops else _sy
            if int(_rsx) < int(_rsy):
                _all_nonneg = False
                break
            _araw = str(abs(int(_rsx) - int(_rsy)))
            _afin = _rev(_araw) if rev_res else _araw
            if _afin != _eo:
                _abs_ok = False
                break
        if _all_nonneg and _abs_ok:
            _abs_raw = str(abs(int(ta) - int(tb)))
            fin = _rev(_abs_raw) if rev_res else _abs_raw
            op_name = "abs_diff"

    # ── Format decoration ─────────────────────────────────────────────────
    if fmt == "always_prefix":
        mag = fin[1:] if fin.startswith("-") else fin
        return q_op + mag
    if fmt == "always_suffix":
        mag = fin[1:] if fin.startswith("-") else fin
        return mag + q_op
    if fmt == "neg_suffix" and fin.startswith("-"):
        return fin[1:] + q_op
    if fmt == "neg_prefix" and fin.startswith("-"):
        return q_op + fin[1:]
    # "num" with negative result: apply global hint or default to neg_prefix.
    if fmt == "num" and fin.startswith("-"):
        if global_neg_pfx:
            return q_op + fin[1:]
        if global_neg_sfx:
            return fin[1:] + q_op
        return q_op + fin[1:]
    return fin
