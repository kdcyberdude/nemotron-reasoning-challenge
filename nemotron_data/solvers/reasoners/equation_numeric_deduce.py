#!/usr/bin/env python3
"""Intuitive chain-of-thought for equation_numeric_deduce.

Traces follow the same decision path as ``eqnum_deduce.solve`` but explain each step
in plain language (no function-call dumps, no full formula table).
"""
from __future__ import annotations

from typing import Any

import eqnum_deduce as ed

_EXPR_RE = ed._EXPR_RE

# Short human names for formulas (only names we actually emit in traces).
_FORMULA_READABLE: dict[str, str] = {
    "add": "add A and B",
    "sub_ab": "subtract B from A (A − B)",
    "sub_ba": "subtract A from B (B − A)",
    "abs_diff": "absolute difference |A − B|",
    "neg_abs_diff": "negative absolute difference −|A − B|",
    "mul": "multiply A × B",
    "mul_p1": "multiply then add 1",
    "mul_m1": "multiply then subtract 1",
    "add_p1": "add A + B + 1",
    "add_m1": "add A + B − 1",
    "sub_ab_p1": "A − B + 1",
    "sub_ab_m1": "A − B − 1",
    "neg_add": "negative sum −(A + B)",
    "neg_mul": "negative product −(A × B)",
    "concat": "concatenate digits: write A then B",
    "rconcat": "concatenate digits: write B then A",
    "concat_int": "concatenate as one integer (drop leading zeros)",
    "rconcat_int": "concatenate B then A as one integer",
    "min_mod": "smaller of (A mod B) and (B mod A)",
    "maxmod_min": "larger mod smaller (max(A,B) mod min(A,B))",
    "fdiv_ab": "integer division A ÷ B",
    "fdiv_ba": "integer division B ÷ A",
    "mod_ab": "remainder A mod B",
    "mod_ba": "remainder B mod A",
    "d_abs_diff": "per-digit absolute differences (tens, then units)",
    "d_add_m10": "per-digit sums mod 10",
    "d_mul": "multiply corresponding digits",
    "cross_mul": "cross multiply and add",
    "cross_mul_r": "cross multiply (reversed pairing) and add",
    "det": "2×2 determinant a0·b1 − a1·b0",
    "abs_det": "absolute determinant",
    "lead_zero_digit_sub": "sum of B's digits minus sum of A's digits (B has leading 0)",
    "rev_a_plus_b": "reverse A's digits, then add B",
    "rev_b_plus_a": "reverse B's digits, then add A",
}


def _readable_formula(name: str) -> str:
    return _FORMULA_READABLE.get(name, name.replace("_", " "))


def _encoding_note(rev_ops: bool, rev_res: bool) -> str:
    parts: list[str] = []
    if rev_ops:
        parts.append("reverse both operand digit-strings before computing")
    if rev_res:
        parts.append("reverse the result digits after computing")
    if not parts:
        return "use operands and result as written (no digit reversal)"
    return "; ".join(parts).capitalize() + "."


def _output_style_note(puz: ed.Puzzle, op: str) -> str:
    grp = puz.by_op.get(op, [])
    if not grp:
        return ""
    kinds = [ed._strip_output(o, op)[0] for _, _, o in grp]
    plain = sum(1 for k in kinds if k == "plain")
    pfx = sum(1 for k in kinds if k == "op_prefix")
    sfx = sum(1 for k in kinds if k == "op_suffix")
    n = len(grp)
    if pfx == n:
        return (
            f"Every example with '{op}' shows the operator **before** the number "
            f"(e.g. {grp[0][2]})."
        )
    if sfx == n:
        return (
            f"Every example with '{op}' shows the operator **after** the number "
            f"(e.g. {grp[0][2]})."
        )
    if plain == n:
        return f"Every example with '{op}' is a plain signed number (no operator decoration)."
    return (
        f"Examples with '{op}' mix styles ({pfx} prefixed, {sfx} suffixed, {plain} plain) "
        "— we read the numeric core under each decoration."
    )


def _verify_rows(
    grp: list[tuple[str, str, str]],
    op_char: str,
    rev_ops: bool,
    rev_res: bool,
    op_name: str,
    fmt: str,
) -> list[str]:
    lines: list[str] = []
    _, tr = ed._detect_fmt(grp, op_char)
    for ax, bx, expected in tr:
        rax = ax[::-1] if rev_ops else ax
        rbx = bx[::-1] if rev_ops else bx
        raw = ed._apply(op_name, int(rax), int(rbx), rax, rbx)
        fin = ed._rev(raw) if rev_res else raw if raw is not None else "?"
        ok = fin == expected
        enc = ""
        if rev_ops or rev_res:
            enc = f" (operands {ax},{bx}" + (f" → work on {rax},{rbx}" if rev_ops else "")
            if rev_res and raw is not None:
                enc += f"; raw {raw} → {fin}"
            enc += ")"
        mark = "✓" if ok else "✗"
        lines.append(
            f"  {mark} {ax} {op_char} {bx} = {expected}: "
            f"{_readable_formula(op_name)} → {fin}{enc}"
        )
    return lines


def _compute_query_core(
    puz: ed.Puzzle,
    rev_ops: bool,
    rev_res: bool,
    op_name: str,
) -> tuple[str | None, list[str]]:
    ta = puz.q_a[::-1] if rev_ops else puz.q_a
    tb = puz.q_b[::-1] if rev_ops else puz.q_b
    lines: list[str] = []
    if rev_ops:
        lines.append(f"  Reverse operands for the question: A={puz.q_a}→{ta}, B={puz.q_b}→{tb}.")
    raw = ed._apply(op_name, int(ta), int(tb), ta, tb)
    if raw is None:
        return None, lines
    fin = ed._rev(raw) if rev_res else raw
    lines.append(f"  Compute: {_readable_formula(op_name)} on ({ta}, {tb}) → {raw}.")
    if rev_res:
        lines.append(f"  Reverse result digits: {raw} → {fin}.")
    else:
        lines.append(f"  Numeric core for the answer: {fin}.")
    return fin, lines


def _format_explanation(
    puz: ed.Puzzle,
    fin: str,
    fmt: str,
    op_name: str,
    rev_ops: bool,
    rev_res: bool,
    default: str,
) -> list[str]:
    op = puz.q_op
    mag = fin[1:] if fin.startswith("-") else fin
    lines: list[str] = []
    prof = ed._train_profile(puz, op)

    if default == fin:
        lines.append(
            "  Training outputs use plain numbers for this operator, so we keep a plain core."
        )
        return lines

    if default == op + mag:
        lines.append(
            f"  Match training style: put '{op}' **before** the magnitude {mag} → {default}."
        )
        return lines

    if default == mag + op:
        lines.append(
            f"  Match training style: put '{op}' **after** the magnitude {mag} → {default}."
        )
        return lines

    if default == mag and prof.other_ops_plain and len(puz.by_op) >= 2:
        lines.append(
            "  Other operators in this puzzle use plain numbers only. "
            "Even though this operator is decorated in training, the question answer "
            f"drops decoration → plain {mag}."
        )
        return lines

    if default.startswith("-") or fin.startswith("-"):
        lines.append(f"  Apply sign/decoration rules ({fmt}) → {default}.")
    else:
        lines.append(f"  Format the core ({fin}) for the question → {default}.")
    return lines


def reasoning_equation_numeric_deduce(prob: dict[str, Any]) -> str | None:
    """Build a human-readable CoT trace; return None if solver cannot match gold."""
    question = str(prob.get("question", "")).strip()
    examples = prob.get("examples", [])
    gold = str(prob.get("answer", "")).strip()

    answer = ed.solve(question, examples)
    if not answer or answer != gold:
        return None

    puz = ed._parse(question, examples)
    if puz is None or puz.q_op not in puz.by_op:
        return None

    lines: list[str] = []
    lines.append(
        "This puzzle defines a **custom arithmetic rule** for each operator symbol. "
        "Each line is of the form «left operand» «operator» «right operand» = «result». "
        "I will read the examples, find the rule for the question's operator, "
        "then apply it to the question."
    )
    lines.append("")

    # ── Examples ─────────────────────────────────────────────────────────────
    lines.append("**Step 1 — Read the examples**")
    for op in sorted(puz.by_op.keys()):
        lines.append(f"")
        lines.append(f"Operator '{op}':")
        for a, b, o in puz.by_op[op]:
            lines.append(f"  {a} {op} {b} = {o}")
        style = _output_style_note(puz, op)
        if style:
            lines.append(f"  → {style}")
    lines.append("")
    lines.append(
        f"**Step 2 — Question**  {puz.q_a} {puz.q_op} {puz.q_b} = ?  "
        f"(we need the rule for operator '{puz.q_op}', which appears in the examples.)"
    )
    lines.append("")

    # ── Config discovery (same pipeline as solver) ─────────────────────────
    all_op_cfgs = {op: ed._all_cfgs(grp, op) for op, grp in puz.by_op.items()}
    ed._maybe_always_carry(puz, all_op_cfgs)
    majority_pair = ed._majority_encoding(all_op_cfgs)
    op_cfg = ed._choose_configs(puz, all_op_cfgs, majority_pair)
    if puz.q_op not in op_cfg:
        return None

    cfg = op_cfg[puz.q_op]
    rev_ops, rev_res, fmt, op_name = cfg
    q_grp = puz.by_op[puz.q_op]

    lines.append(f"**Step 3 — Find the rule for '{puz.q_op}'**")
    cfgs = all_op_cfgs.get(puz.q_op, [])
    if len(cfgs) == 1:
        lines.append("  Only one formula fits all training rows for this operator.")
    else:
        lines.append(
            f"  {len(cfgs)} formulas fit the training rows; I pick the one that matches "
            "how other operators in this puzzle encode operands/results."
        )
        if majority_pair:
            lines.append(
                f"  Puzzle-wide encoding vote favors rev_ops={majority_pair[0]}, "
                f"rev_res={majority_pair[1]}."
            )

    lines.append(f"  Chosen rule: **{_readable_formula(op_name)}**.")
    lines.append(f"  {_encoding_note(rev_ops, rev_res)}")
    lines.append("  Check on training rows:")
    lines.extend(_verify_rows(q_grp, puz.q_op, rev_ops, rev_res, op_name, fmt))
    lines.append("")

    # ── Core on question ─────────────────────────────────────────────────────
    lines.append("**Step 4 — Apply the rule to the question**")
    fin, core_lines = _compute_query_core(puz, rev_ops, rev_res, op_name)
    if fin is None:
        return None
    lines.extend(core_lines)

    # Replay post-core adjustments from solve()
    minus_cfgs = all_op_cfgs.get("-", [])

    if puz.q_op == "-" and len(puz.by_op) == 1:
        grp = puz.by_op["-"]
        if grp and all(o.startswith("-") for _, _, o in grp):
            for c in minus_cfgs:
                if c[3] == "neg_abs_diff" and c[0] == rev_ops and c[1] == rev_res:
                    if ed._rows_fit(grp, c[0], c[1], "neg_abs_diff"):
                        alt = ed._core_from_cfg(puz, c)
                        if alt is not None:
                            fin = alt
                            cfg = c
                            rev_ops, rev_res, fmt, op_name = c
                            lines.append(
                                "  All training outputs are negative → use "
                                "negative absolute difference for the question core."
                            )
                            lines.append(f"  Updated core: {fin}.")
                            break

    swapped = False
    if ed._should_swap_sub_to_abs(puz, puz.by_op.get("-", []), cfg, fin, minus_cfgs):
        for c in minus_cfgs:
            if c[0] != rev_ops or c[1] != rev_res or c[3] != "abs_diff":
                continue
            if not ed._rows_fit(puz.by_op["-"], c[0], c[1], "abs_diff"):
                continue
            alt = ed._core_from_cfg(puz, c)
            if alt is not None and not alt.startswith("-"):
                lines.append(
                    "  Subtraction gave a negative core, but every training row for '-' "
                    "is a positive magnitude. The puzzle wants |A−B|, not a negative difference."
                )
                lines.append(f"  Switch to absolute difference → core {alt}.")
                fin = alt
                cfg = c
                rev_ops, rev_res, fmt, op_name = c
                swapped = True
                break

    default = ed._format_query(puz, fin, fmt, op_name, rev_ops, rev_res)

    lines.append("")
    lines.append("**Step 5 — Format the answer (plain number vs operator decoration)**")
    lines.extend(_format_explanation(puz, fin, fmt, op_name, rev_ops, rev_res, default))

    if default != answer:
        lines.append(
            f"  First guess from training decoration alone: {default!r}. "
            "Checking other operators and alternate formulas in this puzzle…"
        )
        if len(cfgs) > 1:
            amb = ed._solve_ambiguous_query(puz, cfgs, majority_pair)
            if amb and amb != default and amb == answer:
                lines.append(
                    f"  A different formula/format fits better → {amb!r}."
                )
            elif amb and amb != answer:
                prof = ed._train_profile(puz, puz.q_op)
                mag = fin[1:] if fin.startswith("-") else fin
                if (
                    puz.q_op == "-"
                    and prof.all_out_neg
                    and not default.startswith("-")
                    and amb.startswith("-")
                    and amb.lstrip("-") == mag
                ):
                    lines.append(
                        "  Training uses negative cores for '−' but the question wants "
                        f"a positive magnitude → {answer!r}."
                    )
                elif default.startswith(puz.q_op) and answer == mag:
                    lines.append(
                        "  Other operators use plain numbers, so the question drops the "
                        f"operator decoration → plain {answer!r}."
                    )
                elif default.endswith(puz.q_op) and answer == mag:
                    lines.append(
                        "  Drop suffix decoration on the question → plain "
                        f"{answer!r}."
                    )
                else:
                    lines.append(f"  Final formatted answer: {answer!r}.")
            else:
                lines.append(f"  Final formatted answer: {answer!r}.")
        else:
            lines.append(f"  Final formatted answer: {answer!r}.")
    elif swapped:
        lines.append(f"  Final formatted answer: {answer!r}.")

    lines.append("")
    lines.append("**Final answer**")
    lines.append(f"The answer is \\boxed{{{answer}}}")
    return "\n".join(lines)
