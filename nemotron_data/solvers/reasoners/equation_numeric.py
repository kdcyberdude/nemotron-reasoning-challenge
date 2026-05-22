"""CoT reasoning generator for equation_numeric_deduce and equation_numeric_guess."""

from __future__ import annotations

import re as _re

# ── Formula reference table shown in every trace ──────────────────────────────
# This is foundational knowledge about the category: the complete set of possible
# operations, encoding variants, and decoration rules that govern these puzzles.

_FORMULA_TABLE = """\
Formula reference table (all possible operations on operands A, B):
  Basic arithmetic:
    add:              A + B
    sub_ab:           A - B
    sub_ba:           B - A
    abs_diff:         |A - B|
    neg_abs_diff:     -(|A - B|)
    mul:              A × B
    mul_p1:           A × B + 1
    mul_m1:           A × B - 1
    add_p1:           A + B + 1
    add_m1:           A + B - 1
    sub_ab_p1:        A - B + 1
    sub_ab_m1:        A - B - 1
    neg_add:          -(A + B)
    neg_mul:          -(A × B)
    fdiv_ab:          A ÷ B  (floor division)
    fdiv_ba:          B ÷ A  (floor division)
    mod_ab:           A mod B
    mod_ba:           B mod A
    min_mod:          min(A mod B, B mod A)
  String operations:
    concat:           str(A) + str(B)
    rconcat:          str(B) + str(A)
    concat_int:       int(str(A) + str(B))   (strips leading zeros)
    rconcat_int:      int(str(B) + str(A))   (strips leading zeros)
  Digit-wise (2-digit operands A=[a0 a1], B=[b0 b1]):
    d_abs_diff:       str(|a0-b0|) + str(|a1-b1|)
    d_add_m10:        str((a0+b0)%10) + str((a1+b1)%10)
    d_mul:            str(a0*b0) + str(a1*b1)
    cross_mul:        a0*b0 + a1*b1
    cross_mul_r:      a0*b1 + a1*b0
    det:              a0*b1 - a1*b0
    abs_det:          |a0*b1 - a1*b0|
    tens_diff:        a0 - b0
    units_diff:       a1 - b1
    tens_abs:         |a0 - b0|
    units_abs:        |a1 - b1|
    d_sub_ab:         str(a0-b0) + str(a1-b1)
    d_sub_ba:         str(b0-a0) + str(b1-a1)
    tens_sub_ba:      b0 - a0
    units_sub_ba:     b1 - a1
    all_digit_sum:    a0 + a1 + b0 + b1
    digit_sum_a:      a0 + a1
    digit_sum_b:      b0 + b1
    digit_sum_diff:   (a0+a1) - (b0+b1)
    digit_sum_diff_ba:(b0+b1) - (a0+a1)
    digit_sum_abs_diff: |(a0+a1) - (b0+b1)|
    digit_prod_a:     a0 * a1
    digit_prod_b:     b0 * b1
    digit_prod_sum:   a0*a1 + b0*b1
    interleave_ABAB:  str(a0)+str(b0)+str(a1)+str(b1)
    interleave_BABA:  str(b0)+str(a0)+str(b1)+str(a1)
    interleave_ABBA:  str(a0)+str(b0)+str(b1)+str(a1)

Operand encoding variants:
  rev_ops=False  use A, B as given
  rev_ops=True   reverse digits of both A and B before applying the formula
                 (e.g. A=34, B=21 becomes A=43, B=12)

Result encoding variants:
  rev_res=False  result as computed
  rev_res=True   reverse the result digits
                 (e.g. result=17 becomes 71; result=-23 becomes -32)

Decoration rules (op_char = the operator symbol in the expression):
  num:           plain number, possibly negative  (e.g. -13)
  neg_prefix:    replace leading "-" with op_char (e.g. -13 with op=/ → /13)
  neg_suffix:    magnitude + op_char suffix        (e.g. -13 with op=/ → 13/)
  always_prefix: op_char always prepended to magnitude regardless of sign
  always_suffix: op_char always appended to magnitude regardless of sign"""

# ── Core algorithm (mirrors equation_numeric.py solve()) ─────────────────────

_EXPR_RE = _re.compile(r"^(\d+)([^\d\s])(\d+)$")


def _cands(a: int, b: int, sa: str, sb: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = [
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
            ("d_abs_diff",         str(abs(d1 - d3)) + str(abs(d2 - d4))),
            ("d_add_m10",          str((d1 + d3) % 10) + str((d2 + d4) % 10)),
            ("d_mul",              str(d1 * d3) + str(d2 * d4)),
            ("cross_mul",          str(d1 * d3 + d2 * d4)),
            ("cross_mul_r",        str(d1 * d4 + d2 * d3)),
            ("det",                str(d1 * d4 - d2 * d3)),
            ("abs_det",            str(abs(d1 * d4 - d2 * d3))),
            ("tens_diff",          str(d1 - d3)),
            ("units_diff",         str(d2 - d4)),
            ("tens_abs",           str(abs(d1 - d3))),
            ("units_abs",          str(abs(d2 - d4))),
            ("d_sub_ab",           str(d1 - d3) + str(d2 - d4)),
            ("d_sub_ba",           str(d3 - d1) + str(d4 - d2)),
            ("tens_sub_ba",        str(d3 - d1)),
            ("units_sub_ba",       str(d4 - d2)),
            ("all_digit_sum",      str(d1 + d2 + d3 + d4)),
            ("digit_sum_a",        str(d1 + d2)),
            ("digit_sum_b",        str(d3 + d4)),
            ("digit_sum_diff",     str((d1 + d2) - (d3 + d4))),
            ("digit_sum_diff_ba",  str((d3 + d4) - (d1 + d2))),
            ("digit_sum_abs_diff", str(abs((d1 + d2) - (d3 + d4)))),
            ("digit_prod_a",       str(d1 * d2)),
            ("digit_prod_b",       str(d3 * d4)),
            ("digit_prod_sum",     str(d1 * d2 + d3 * d4)),
            ("interleave_ABAB",    str(d1) + str(d3) + str(d2) + str(d4)),
            ("interleave_BABA",    str(d3) + str(d1) + str(d4) + str(d2)),
            ("interleave_ABBA",    str(d1) + str(d3) + str(d4) + str(d2)),
        ]
    return out


_BASE_NAMES = {
    "concat", "rconcat", "add", "abs_diff", "sub_ab", "sub_ba",
    "neg_abs_diff", "mul", "mul_p1", "mul_m1", "add_p1", "add_m1",
    "sub_ab_p1", "sub_ab_m1", "neg_add", "neg_mul", "concat_int",
    "rconcat_int", "min_mod", "fdiv_ab", "mod_ab", "fdiv_ba", "mod_ba",
    "d_abs_diff", "d_add_m10", "d_mul", "cross_mul", "cross_mul_r",
    "det", "abs_det", "tens_diff", "units_diff", "tens_abs", "units_abs",
}


def _apply(name: str, a: int, b: int, sa: str, sb: str) -> str | None:
    return next((v for n, v in _cands(a, b, sa, sb) if n == name), None)


def _rev(s: str) -> str:
    return ("-" + s[1:][::-1]) if s.startswith("-") else s[::-1]


def _detect_fmt(group: list, op_char: str) -> tuple[str, list]:
    any_neg_sfx = (op_char != "-") and any(
        o.endswith("-") and len(o) > 1 for _, _, o in group
    )
    any_sfx = any(o.endswith(op_char) and len(o) > 1 for _, _, o in group)
    any_neg_pfx = (op_char != "-") and any(
        o.startswith("-") and len(o) > 1 and not o[1:].startswith(op_char)
        for _, _, o in group
    )
    any_pfx = any(o.startswith(op_char) and len(o) > 1 for _, _, o in group)

    if any_neg_sfx:
        fmt = "neg_suffix"
        tr = [(a, b, "-" + o[:-1] if o.endswith("-") and len(o) > 1 else o)
              for a, b, o in group]
    elif any_sfx:
        fmt = "neg_suffix"
        tr = [(a, b, "-" + o[: -len(op_char)]
               if o.endswith(op_char) and len(o) > 1 else o)
              for a, b, o in group]
    elif any_neg_pfx:
        fmt = "neg_prefix"
        tr = list(group)
    elif any_pfx:
        fmt = "neg_prefix"
        tr = [(a, b, "-" + o[len(op_char):]
               if o.startswith(op_char) and len(o) > 1 else o)
              for a, b, o in group]
    else:
        fmt = "num"
        tr = list(group)
    return fmt, tr


def _find_all_cfgs(group: list, op_char: str, candidate_filter=None) -> list:
    if not group:
        return []
    fmt, tr = _detect_fmt(group, op_char)
    results: list = []
    seen: set = set()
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


def _all_cfgs_for_op(group: list, op_char: str) -> list:
    cfgs = _find_all_cfgs(group, op_char, lambda n: n in _BASE_NAMES)
    if not cfgs:
        cfgs = _find_all_cfgs(group, op_char, lambda n: n not in _BASE_NAMES)
    return cfgs


# ── Main reasoning function ───────────────────────────────────────────────────

def reasoning_equation_numeric(prob: dict) -> str | None:
    """Generate a step-by-step CoT reasoning trace for an equation_numeric problem.

    Returns None if the algorithm cannot determine the answer (trace is not
    emitted for those problems).
    """
    from collections import Counter

    q = str(prob.get("question", "")).strip()
    examples = prob.get("examples", [])
    known_answer = prob.get("answer", "")

    lines: list[str] = []

    # ── Preamble + reference table ────────────────────────────────────────────
    lines.append(
        "We need to discover the custom operator rule defined by the examples. "
        "Each example has the form \"A op B = result\"."
    )
    lines.append("")
    lines.append(_FORMULA_TABLE)
    lines.append("")

    # ── Parse examples ────────────────────────────────────────────────────────
    lines.append("Parsing the examples:")
    by_op: dict[str, list] = {}
    for e in examples:
        iv = str(e["input_value"]).strip()
        ov = str(e["output_value"]).strip()
        mm = _EXPR_RE.fullmatch(iv)
        if not mm:
            return None
        op = mm.group(2)
        by_op.setdefault(op, []).append((mm.group(1), mm.group(3), ov))
        lines.append(f"  {iv} = {ov}  →  A={mm.group(1)}, op='{op}', B={mm.group(3)}, result={ov}")

    lines.append("")

    # ── Parse question ────────────────────────────────────────────────────────
    qm = _EXPR_RE.fullmatch(q)
    if not qm:
        return None
    q_op, q_lv, q_rv = qm.group(2), qm.group(1), qm.group(3)
    lines.append(f"Question: {q}  →  A={q_lv}, op='{q_op}', B={q_rv}")
    lines.append("")

    # ── Operator mode ─────────────────────────────────────────────────────────
    ops_seen = sorted(by_op.keys())
    if q_op in by_op:
        lines.append(
            f"The question operator '{q_op}' appears in the examples (deduce mode): "
            "we can find its rule directly."
        )
    else:
        lines.append(
            f"The question operator '{q_op}' is not in the examples (guess mode). "
            "We must find a single formula consistent across ALL example operators."
        )
    lines.append("")

    # ── Global decoration hints ───────────────────────────────────────────────
    global_neg_pfx = any(
        any(o.startswith(op) and len(o) > 1 for _, _, o in grp)
        for op, grp in by_op.items()
    )
    global_neg_sfx = (not global_neg_pfx) and any(
        any(o.endswith(op) and len(o) > 1 for _, _, o in grp)
        for op, grp in by_op.items()
    )

    # ── Find valid configs per operator ───────────────────────────────────────
    lines.append("Finding valid (formula, encoding) configurations for each operator:")
    all_op_cfgs: dict[str, list] = {}
    for op_char in ops_seen:
        group = by_op[op_char]
        fmt, _ = _detect_fmt(group, op_char)
        cfgs = _all_cfgs_for_op(group, op_char)
        all_op_cfgs[op_char] = cfgs
        lines.append("")
        lines.append(f"  Operator '{op_char}' ({len(group)} example(s), format: {fmt}):")
        for a, b, o in group:
            lines.append(f"    {a} {op_char} {b} = {o}")
        if cfgs:
            for ro, rr, fmt2, name in cfgs[:8]:
                enc = f"rev_ops={ro}, rev_res={rr}"
                lines.append(f"    ✓ {name:22s} [{enc}, fmt={fmt2}]")
            if len(cfgs) > 8:
                lines.append(f"    ... ({len(cfgs) - 8} more valid formulas)")
        else:
            lines.append("    (no valid formula found in base set)")

    # ── Always-prefix / always-suffix check ───────────────────────────────────
    def _all_carry(suffix=False):
        ops = [(oc, grp) for oc, grp in by_op.items() if oc != "-" and grp]
        if not ops:
            return False
        return all(
            all((o.endswith(oc) if suffix else o.startswith(oc)) and len(o) > 1
                for _, _, o in grp)
            for oc, grp in ops
        )

    always_pfx = always_sfx = False
    if q_op in by_op:
        if _all_carry(suffix=False):
            grp = by_op[q_op]
            ap_group = [(a, b, o[1:]) for a, b, o in grp]
            ap_raw = _find_all_cfgs(ap_group, q_op, lambda n: n in _BASE_NAMES)
            if not ap_raw:
                ap_raw = _find_all_cfgs(ap_group, q_op, lambda n: n not in _BASE_NAMES)
            ap_cfgs = [(False, False, "always_prefix", name)
                       for ro, rr, _, name in ap_raw if not ro and not rr]
            if ap_cfgs:
                all_op_cfgs[q_op] = ap_cfgs
                always_pfx = True
                lines.append("")
                lines.append(
                    "  Every operator carries its char as a prefix on every output "
                    "→ always_prefix mode."
                )
        elif _all_carry(suffix=True):
            grp = by_op[q_op]
            as_group = [(a, b, o[:-1]) for a, b, o in grp]
            as_raw = _find_all_cfgs(as_group, q_op, lambda n: n in _BASE_NAMES)
            if not as_raw:
                as_raw = _find_all_cfgs(as_group, q_op, lambda n: n not in _BASE_NAMES)
            as_cfgs = [(False, False, "always_suffix", name)
                       for ro, rr, _, name in as_raw if not ro and not rr]
            if as_cfgs:
                all_op_cfgs[q_op] = as_cfgs
                always_sfx = True
                lines.append("")
                lines.append(
                    "  Every operator carries its char as a suffix on every output "
                    "→ always_suffix mode."
                )

    # ── Cross-operator majority vote ───────────────────────────────────────────
    lines.append("")
    lines.append("Cross-operator majority vote on (rev_ops, rev_res) encoding:")
    _pair_order = {(True, True): 0, (False, True): 1, (True, False): 2, (False, False): 3}
    pair_votes: Counter = Counter()
    for op_char, cfgs in all_op_cfgs.items():
        if not cfgs:
            continue
        unique_pairs = set((c[0], c[1]) for c in cfgs)
        if len(unique_pairs) == 1:
            pair = next(iter(unique_pairs))
            pair_votes[pair] += 1
            lines.append(f"  op '{op_char}': uniquely pins {pair} → +1 vote")
        else:
            for pair in unique_pairs:
                pair_votes[pair] += 0.5
            lines.append(
                f"  op '{op_char}': ambiguous {sorted(unique_pairs)} → +0.5 each"
            )

    if pair_votes:
        majority_pair = max(
            pair_votes, key=lambda p: (pair_votes[p], -_pair_order.get(p, 99))
        )
        lines.append(f"Vote totals: {dict(pair_votes)}  →  majority pair = {majority_pair}")
    else:
        majority_pair = None
        lines.append("  (no votes cast)")

    # ── Pick best config per operator ─────────────────────────────────────────
    def _pick_cfg(cfgs):
        if not cfgs:
            return None
        if majority_pair:
            preferred = [c for c in cfgs if (c[0], c[1]) == majority_pair]
            if preferred:
                return preferred[0]
        return cfgs[0]

    op_cfg: dict[str, tuple] = {}
    for op_char, cfgs in all_op_cfgs.items():
        cfg = _pick_cfg(cfgs)
        if cfg is not None:
            op_cfg[op_char] = cfg

    # ── Guess fallback: combine all examples ──────────────────────────────────
    if q_op not in op_cfg:
        all_group = [(a, b, o) for grp in by_op.values() for a, b, o in grp]
        cfgs = _all_cfgs_for_op(all_group, q_op)
        cfg = _pick_cfg(cfgs)
        if cfg is None:
            return None  # algorithm cannot determine answer
        op_cfg[q_op] = cfg
        lines.append("")
        lines.append(
            f"Guess mode: merged all {len(all_group)} examples across operators "
            f"to find config for '{q_op}': {cfg}"
        )

    if q_op not in op_cfg:
        return None

    # ── Apply config to question ──────────────────────────────────────────────
    lines.append("")
    rev_ops, rev_res, fmt, op_name = op_cfg[q_op]
    lines.append(
        f"Chosen config for '{q_op}': formula={op_name}, "
        f"rev_ops={rev_ops}, rev_res={rev_res}, decoration={fmt}"
    )

    ta = q_lv[::-1] if rev_ops else q_lv
    tb = q_rv[::-1] if rev_ops else q_rv
    if rev_ops:
        lines.append(f"  Reverse operands: A={q_lv}→{ta}, B={q_rv}→{tb}")

    raw = _apply(op_name, int(ta), int(tb), ta, tb)
    if raw is None:
        return None

    fin = _rev(raw) if rev_res else raw
    if rev_res:
        lines.append(f"  {op_name}({ta}, {tb}) = {raw}  →  reversed: {fin}")
    else:
        lines.append(f"  {op_name}({ta}, {tb}) = {raw}")

    # abs_diff post-hoc heuristic (same logic as solver)
    if (op_name == "sub_ab" and fmt == "num" and fin.startswith("-")
            and not global_neg_pfx and not global_neg_sfx
            and q_op != "-" and majority_pair == (True, True)
            and q_op in by_op):
        _grp = by_op[q_op]
        _abs_ok = True
        for _sx, _sy, _eo in _grp:
            _rsx = _sx[::-1] if rev_ops else _sx
            _rsy = _sy[::-1] if rev_ops else _sy
            _araw = str(abs(int(_rsx) - int(_rsy)))
            _afin = _rev(_araw) if rev_res else _araw
            if _afin != _eo:
                _abs_ok = False
                break
        if _abs_ok:
            _abs_raw = str(abs(int(ta) - int(tb)))
            fin = _rev(_abs_raw) if rev_res else _abs_raw
            op_name = "abs_diff"
            lines.append(
                f"  Training was degenerate (all |A|>|B| after encoding): "
                f"sub_ab and abs_diff agree on training → prefer abs_diff → {fin}"
            )

    # Decoration
    if fmt == "always_prefix":
        mag = fin[1:] if fin.startswith("-") else fin
        answer = q_op + mag
    elif fmt == "always_suffix":
        mag = fin[1:] if fin.startswith("-") else fin
        answer = mag + q_op
    elif fmt == "neg_suffix" and fin.startswith("-"):
        answer = fin[1:] + q_op
    elif fmt == "neg_prefix" and fin.startswith("-"):
        answer = q_op + fin[1:]
    elif fmt == "num" and fin.startswith("-"):
        if global_neg_pfx:
            answer = q_op + fin[1:]
        elif global_neg_sfx:
            answer = fin[1:] + q_op
        else:
            answer = q_op + fin[1:]
    else:
        answer = fin

    if answer != fin:
        lines.append(f"  Apply decoration ({fmt}): {fin} → {answer}")

    # ── Verify against ground truth ───────────────────────────────────────────
    if answer != known_answer:
        return None  # algorithm gave wrong answer; skip this trace

    lines.append("")
    lines.append("I will now return the answer in \\boxed{}")
    lines.append(f"The answer in \\boxed{{–}} is \\boxed{{{answer}}}")
    return "\n".join(lines)
