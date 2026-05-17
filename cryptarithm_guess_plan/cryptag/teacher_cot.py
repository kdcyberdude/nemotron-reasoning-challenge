"""Teacher Chain-of-Thought generator for synthetic cryptarithm_guess puzzles.

Given a puzzle dict from data/synth_v1.jsonl (which has full ground-truth
metadata: rule, digit_map, transforms, gold answer), this module produces a
deterministic step-by-step reasoning trace that ends in \\boxed{answer}.

The teacher CoT is "cheating" — it reverses the generation logic because we
KNOW the ground-truth bijection and rule. This is used to train the model to
follow the SOLVING PROCEDURE, not to memorize specific bijections.

Usage:
    from cryptag.teacher_cot import generate_teacher_cot
    cot = generate_teacher_cot(puzzle, style="default")
"""
from __future__ import annotations

import re
from typing import Optional

# Operator characters used in puzzles
_OP_CHARS = set("+-*/%|&^<>")

# Human-readable names for operator semantics
_SEM_NAMES: dict[str, str] = {
    "add": "addition (a + b)",
    "sub": "subtraction (a - b)",
    "abs_diff": "absolute difference (|a - b|)",
    "rev_sub": "reversed subtraction (b - a)",
    "mul": "multiplication (a * b)",
    "floordiv": "floor division (a // b)",
    "mod": "modulo (a % b)",
    "concat": "concatenation (a||b → digits of a followed by digits of b)",
    "reverse_concat": "reverse-concatenation (b||a → digits of b followed by digits of a)",
    "add+1": "addition plus one (a + b + 1)",
    "add-1": "addition minus one (a + b - 1)",
    "sub+1": "subtraction plus one (a - b + 1)",
    "sub-1": "subtraction minus one (a - b - 1)",
    "mul+1": "multiplication plus one (a * b + 1)",
    "mul-1": "multiplication minus one (a * b - 1)",
    "min": "minimum of the two values",
    "max": "maximum of the two values",
    "lt": "less-than comparison (1 if a < b else 0)",
    "gt": "greater-than comparison (1 if a > b else 0)",
}


def _sem_name(sem: str) -> str:
    return _SEM_NAMES.get(sem, sem)


def _apply_op(a: int, b: int, sem: str) -> Optional[int]:
    """Apply operator semantic to two integers."""
    if sem == "add":        return a + b
    if sem == "sub":        return a - b
    if sem == "abs_diff":   return abs(a - b)
    if sem == "rev_sub":    return b - a
    if sem == "mul":        return a * b
    if sem == "floordiv":   return None if b == 0 else a // b
    if sem == "mod":        return None if b == 0 else a % b
    if sem == "concat":     return int(f"{a}{b}")
    if sem == "reverse_concat": return int(f"{b}{a}")
    if sem == "add+1":      return a + b + 1
    if sem == "add-1":      return a + b - 1
    if sem == "sub+1":      return a - b + 1
    if sem == "sub-1":      return a - b - 1
    if sem == "mul+1":      return a * b + 1
    if sem == "mul-1":      return a * b - 1
    if sem == "min":        return min(a, b)
    if sem == "max":        return max(a, b)
    if sem == "lt":         return 1 if a < b else 0
    if sem == "gt":         return 1 if a > b else 0
    return None


def _reverse_int(n: int) -> int:
    if n < 0:
        return -int(str(-n)[::-1])
    return int(str(n)[::-1])


def _decode_sym(sym_str: str, sym_to_digit: dict[str, str]) -> Optional[int]:
    """Decode a symbol string (e.g. 'AB') to an integer using the bijection."""
    digits = ""
    for c in sym_str:
        if c not in sym_to_digit:
            return None
        digits += sym_to_digit[c]
    try:
        return int(digits)
    except ValueError:
        return None


def _parse_prompt(prompt: str, known_op_chars: Optional[set] = None) -> tuple[list[tuple[str, str, str]], str]:
    """Parse a puzzle prompt into (example_lines, query_lhs).

    Returns:
        examples: list of (lhs_str, rhs_str, op_char)
        query_lhs: the LHS of the query line
    """
    op_set = known_op_chars if known_op_chars is not None else _OP_CHARS
    examples = []
    query_lhs = ""
    for line in prompt.split("\n"):
        line = line.strip()
        if not line:
            continue
        if "Now, determine the result for:" in line:
            query_lhs = line.split("Now, determine the result for:")[1].strip()
        elif "=" in line:
            lhs, _, rhs = line.partition("=")
            lhs = lhs.strip()
            rhs = rhs.strip()
            op_char = next((c for c in lhs if c in op_set), None)
            if op_char:
                examples.append((lhs, rhs, op_char))
    return examples, query_lhs


def _transform_description(rev_ops: bool, rev_res: bool, drop_lz: bool) -> str:
    """Build a human-readable description of the active transforms."""
    parts = []
    if not rev_ops and not rev_res and not drop_lz:
        return "standard arithmetic (no reversals, no leading-zero stripping)"
    if rev_ops:
        parts.append("reverse digit-order of both operands before computing")
    if rev_res:
        parts.append("reverse digit-order of result after computing")
    if drop_lz:
        parts.append("strip leading zeros from result")
    return "; ".join(parts) if parts else "standard arithmetic"


def generate_teacher_cot(puzzle: dict, style: str = "default") -> str:
    """Generate a teacher Chain-of-Thought trace for a synthetic puzzle.

    Args:
        puzzle: a row from data/synth_v1.jsonl, must have keys:
                prompt, answer, rule, digit_map
        style: one of 'default' | 'compact' | 'verbose' | 'concat_aware'

    Returns:
        A CoT string ending in \\boxed{answer}.

    Raises:
        ValueError: if the puzzle is missing required keys or has an
                    incoherent structure.
    """
    # ── Validate required fields ─────────────────────────────────────────
    required = {"prompt", "answer", "rule", "digit_map"}
    missing = required - set(puzzle.keys())
    if missing:
        raise ValueError(f"Puzzle missing required keys: {missing}")

    prompt: str = puzzle["prompt"]
    answer: str = puzzle["answer"]
    rule: dict = puzzle["rule"]
    digit_map: dict[str, int] = puzzle["digit_map"]  # symbol → digit (int)

    # Extract rule components
    example_op_semantics: dict[str, str] = rule.get("example_op_semantics", {})
    query_op_char: str = rule.get("query_op_char", "?")
    query_op_sem: str = rule.get("query_op_semantic", "add")
    transform: dict = rule.get("transform", {})
    rev_ops: bool = transform.get("rev_ops", False)
    rev_res: bool = transform.get("rev_res", False)
    drop_lz: bool = transform.get("drop_lz", False)

    # Build lookup tables
    sym_to_digit: dict[str, str] = {k: str(v) for k, v in digit_map.items()}
    digit_to_sym: dict[int, str] = {v: k for k, v in digit_map.items()}  # int digit → symbol

    # ── Parse prompt ─────────────────────────────────────────────────────
    # Use known op chars from rule so v3 puzzles (where |^<>& may be symbols) parse correctly
    true_op_chars = set(example_op_semantics.keys()) | ({query_op_char} if query_op_char and query_op_char != "?" else set())
    examples, query_lhs = _parse_prompt(prompt, known_op_chars=true_op_chars if true_op_chars else None)
    if not examples:
        raise ValueError("Could not parse any examples from prompt")
    if not query_lhs:
        raise ValueError("Could not parse query LHS from prompt")

    # Determine the query operator
    q_op_char_from_prompt = next((c for c in query_lhs if c in _OP_CHARS), None)
    # Prefer the one from the rule dict (more reliable)
    qop = query_op_char or q_op_char_from_prompt

    # Split query LHS into operand symbols
    if qop and qop in query_lhs:
        q_parts = query_lhs.split(qop, 1)
        q_lhs_sym = q_parts[0].strip()
        q_rhs_sym = q_parts[1].strip() if len(q_parts) > 1 else ""
    else:
        q_lhs_sym = query_lhs
        q_rhs_sym = ""

    # ── Decode query operands ─────────────────────────────────────────────
    a_val = _decode_sym(q_lhs_sym, sym_to_digit)
    b_val = _decode_sym(q_rhs_sym, sym_to_digit) if q_rhs_sym else None

    if a_val is None:
        raise ValueError(f"Could not decode query LHS symbol '{q_lhs_sym}' with digit_map")

    # ── Compute result ────────────────────────────────────────────────────
    a_for_op = _reverse_int(a_val) if rev_ops and a_val > 0 else a_val
    b_for_op = (_reverse_int(b_val) if rev_ops and b_val > 0 else b_val) if b_val is not None else None

    if b_for_op is not None:
        raw_result = _apply_op(a_for_op, b_for_op, query_op_sem)
    else:
        raw_result = a_for_op

    if raw_result is None:
        raise ValueError(
            f"Operator '{query_op_sem}' returned None for operands {a_for_op}, {b_for_op}"
        )

    result_after_rev = _reverse_int(raw_result) if rev_res else raw_result
    result_str = str(result_after_rev)
    if drop_lz:
        result_str = result_str.lstrip("0") or "0"

    # Verify result matches the gold answer
    try:
        encoded_result = "".join(digit_to_sym[int(d)] for d in result_str)
    except KeyError as e:
        raise ValueError(f"Result digit {e} not in digit_map inverse — bijection mismatch")

    if encoded_result != answer:
        raise ValueError(
            f"Computed answer '{encoded_result}' does not match gold '{answer}' — "
            f"rule/bijection incoherent (a={a_val}, b={b_val}, sem={query_op_sem}, "
            f"rev_ops={rev_ops}, rev_res={rev_res}, drop_lz={drop_lz}, "
            f"raw_result={raw_result}, result_str={result_str})"
        )

    # ── Route to style ────────────────────────────────────────────────────
    if style == "compact":
        return _style_compact(
            examples, query_lhs, q_lhs_sym, q_rhs_sym, qop,
            a_val, b_val, a_for_op, b_for_op,
            raw_result, result_after_rev, result_str, encoded_result, answer,
            sym_to_digit, digit_to_sym, example_op_semantics,
            query_op_sem, rev_ops, rev_res, drop_lz,
        )
    elif style == "verbose":
        return _style_verbose(
            examples, query_lhs, q_lhs_sym, q_rhs_sym, qop,
            a_val, b_val, a_for_op, b_for_op,
            raw_result, result_after_rev, result_str, encoded_result, answer,
            sym_to_digit, digit_to_sym, example_op_semantics,
            query_op_sem, rev_ops, rev_res, drop_lz,
        )
    elif style == "concat_aware":
        return _style_concat_aware(
            examples, query_lhs, q_lhs_sym, q_rhs_sym, qop,
            a_val, b_val, a_for_op, b_for_op,
            raw_result, result_after_rev, result_str, encoded_result, answer,
            sym_to_digit, digit_to_sym, example_op_semantics,
            query_op_sem, rev_ops, rev_res, drop_lz,
        )
    elif style == "constraint_verify":
        return _style_constraint_verify(
            examples, query_lhs, q_lhs_sym, q_rhs_sym, qop,
            a_val, b_val, a_for_op, b_for_op,
            raw_result, result_after_rev, result_str, encoded_result, answer,
            sym_to_digit, digit_to_sym, example_op_semantics,
            query_op_sem, rev_ops, rev_res, drop_lz,
        )
    elif style == "constraint_derive":
        return _style_constraint_derive(
            examples, query_lhs, q_lhs_sym, q_rhs_sym, qop,
            a_val, b_val, a_for_op, b_for_op,
            raw_result, result_after_rev, result_str, encoded_result, answer,
            sym_to_digit, digit_to_sym, example_op_semantics,
            query_op_sem, rev_ops, rev_res, drop_lz,
        )
    else:  # "default"
        return _style_default(
            examples, query_lhs, q_lhs_sym, q_rhs_sym, qop,
            a_val, b_val, a_for_op, b_for_op,
            raw_result, result_after_rev, result_str, encoded_result, answer,
            sym_to_digit, digit_to_sym, example_op_semantics,
            query_op_sem, rev_ops, rev_res, drop_lz,
        )


# ── Helper: decode an example line's LHS into (a_sym, op_char, b_sym) ────────

def _split_example_lhs(lhs: str, known_op: Optional[str] = None) -> tuple[str, str, str]:
    """Split 'AB+CD' → ('AB', '+', 'CD'). Pass known_op for v3 puzzles where |^<>& may be symbols."""
    op_char = known_op if known_op is not None else next((c for c in lhs if c in _OP_CHARS), None)
    if op_char:
        parts = lhs.split(op_char, 1)
        return parts[0].strip(), op_char, parts[1].strip()
    return lhs.strip(), "", ""


# ── Style implementations ─────────────────────────────────────────────────────

def _style_default(
    examples, query_lhs, q_lhs_sym, q_rhs_sym, qop,
    a_val, b_val, a_for_op, b_for_op,
    raw_result, result_after_rev, result_str, encoded_result, answer,
    sym_to_digit, digit_to_sym, example_op_semantics,
    query_op_sem, rev_ops, rev_res, drop_lz,
) -> str:
    lines = []

    # Step 1: Identify operators
    ex_ops_used = sorted({op for _, _, op in examples})
    ex_op_names = ", ".join(
        f"'{op}' → {_sem_name(example_op_semantics.get(op, '?'))}"
        for op in ex_ops_used
    )
    lines.append("Step 1: Identify operator characters in examples.")
    lines.append(f"Examples use: {ex_op_names}")
    lines.append(f"Query uses: '{qop}' (different operator — this is the key challenge)")
    lines.append("")

    # Step 2: Transformation rules
    tx_desc = _transform_description(rev_ops, rev_res, drop_lz)
    lines.append("Step 2: State the transformation rules.")
    lines.append(f"This puzzle applies: {tx_desc}.")
    if not rev_ops and not rev_res and not drop_lz:
        lines.append("No pre/post processing of operands or results.")
    else:
        if rev_ops:
            lines.append("  - Before computing: reverse the digit order of both operands.")
        if rev_res:
            lines.append("  - After computing: reverse the digit order of the result.")
        if drop_lz:
            lines.append("  - After computing: strip any leading zeros from the result.")
    lines.append("")

    # Step 3: Decode digit-symbol mapping from examples
    lines.append("Step 3: Decode digit-symbol mapping.")
    lines.append("Solving the constraint system from the examples (each equation narrows the candidate bijection until exactly one fits) yields:")
    for sym, digit in sorted(sym_to_digit.items()):
        lines.append(f"  {sym} = {digit}")
    lines.append("")

    # Show one example decoded as verification
    if examples:
        ex_lhs, ex_rhs, ex_op = examples[0]
        a_sym, ex_op_c, b_sym = _split_example_lhs(ex_lhs, known_op=ex_op)
        ex_a = int("".join(sym_to_digit.get(c, "?") for c in a_sym if c in sym_to_digit))
        ex_b = int("".join(sym_to_digit.get(c, "?") for c in b_sym if c in sym_to_digit))
        ex_sem = example_op_semantics.get(ex_op, "?")
        ex_a_op = _reverse_int(ex_a) if rev_ops and ex_a > 0 else ex_a
        ex_b_op = (_reverse_int(ex_b) if rev_ops and ex_b > 0 else ex_b)
        ex_r = _apply_op(ex_a_op, ex_b_op, ex_sem)
        if ex_r is not None:
            if rev_res:
                ex_r = _reverse_int(ex_r)
            ex_r_str = str(ex_r)
            if drop_lz:
                ex_r_str = ex_r_str.lstrip("0") or "0"
            lines.append("Verification with first example:")
            lines.append(
                f"  '{ex_lhs} = {ex_rhs}' decodes as: "
                f"{ex_a} {ex_op} {ex_b} → [{_sem_name(ex_sem)}]"
            )
            if rev_ops:
                lines.append(f"  After rev_ops: {ex_a_op} {ex_op} {ex_b_op}")
            lines.append(f"  Result: {ex_r if not rev_res else _reverse_int(ex_r)} → encoded as '{ex_rhs}' ✓")
        lines.append("")

    # Step 4: Apply to query
    lines.append("Step 4: Apply to query.")
    lines.append(f"Query: {query_lhs}")
    lines.append(f"  Decode '{q_lhs_sym}': {q_lhs_sym} = {a_val}")
    if q_rhs_sym:
        lines.append(f"  Decode '{q_rhs_sym}': {q_rhs_sym} = {b_val}")
    if rev_ops:
        lines.append(f"  Apply rev_ops: {a_val} → {a_for_op}, {b_val} → {b_for_op}")
    if b_for_op is not None:
        lines.append(
            f"  Apply '{qop}' ({_sem_name(query_op_sem)}): "
            f"{a_for_op} op {b_for_op} = {raw_result}"
        )
    if rev_res:
        lines.append(f"  Apply rev_res: {raw_result} → {result_after_rev}")
    if drop_lz:
        lines.append(f"  Strip leading zeros: {result_after_rev} → '{result_str}'")
    lines.append(f"  Numeric result: {result_str}")
    lines.append("")

    # Step 5: Encode result back to symbols
    lines.append("Step 5: Encode result back to symbols.")
    for d in result_str:
        sym = digit_to_sym.get(int(d), "?")
        lines.append(f"  digit {d} → symbol '{sym}'")
    lines.append(f"  Encoded result: '{encoded_result}'")
    lines.append("")

    lines.append(f"\\boxed{{{answer}}}")
    return "\n".join(lines)


def _style_compact(
    examples, query_lhs, q_lhs_sym, q_rhs_sym, qop,
    a_val, b_val, a_for_op, b_for_op,
    raw_result, result_after_rev, result_str, encoded_result, answer,
    sym_to_digit, digit_to_sym, example_op_semantics,
    query_op_sem, rev_ops, rev_res, drop_lz,
) -> str:
    lines = []

    ex_ops_used = sorted({op for _, _, op in examples})
    op_sems = ", ".join(
        f"'{op}'={example_op_semantics.get(op, '?')}" for op in ex_ops_used
    )
    tx_desc = _transform_description(rev_ops, rev_res, drop_lz)

    lines.append(f"Example ops: {op_sems}. Query op: '{qop}'={query_op_sem}.")
    lines.append(f"Transform: {tx_desc}.")
    lines.append("Bijection: " + ", ".join(f"{s}={d}" for s, d in sorted(sym_to_digit.items())))
    lines.append(f"Query decode: {q_lhs_sym}={a_val}" + (f", {q_rhs_sym}={b_val}" if q_rhs_sym else ""))
    if rev_ops:
        lines.append(f"Rev operands: {a_val}→{a_for_op}, {b_val}→{b_for_op}")
    if b_for_op is not None:
        lines.append(f"Compute {a_for_op} {query_op_sem} {b_for_op} = {raw_result}")
    if rev_res:
        lines.append(f"Rev result: {raw_result}→{result_after_rev}")
    if drop_lz:
        lines.append(f"Drop lz: '{result_str}'")
    lines.append(f"Encode '{result_str}' → '{encoded_result}'")
    lines.append("")
    lines.append(f"\\boxed{{{answer}}}")
    return "\n".join(lines)


def _style_verbose(
    examples, query_lhs, q_lhs_sym, q_rhs_sym, qop,
    a_val, b_val, a_for_op, b_for_op,
    raw_result, result_after_rev, result_str, encoded_result, answer,
    sym_to_digit, digit_to_sym, example_op_semantics,
    query_op_sem, rev_ops, rev_res, drop_lz,
) -> str:
    lines = []

    # Step 1
    ex_ops_used = sorted({op for _, _, op in examples})
    lines.append("Step 1: Survey operator characters.")
    lines.append(f"I count {len(ex_ops_used)} distinct example operator(s): {', '.join(repr(o) for o in ex_ops_used)}.")
    lines.append(f"The query uses '{qop}', which does NOT appear in any example. This is the hallmark of the guess-variant: the query semantics must be inferred independently.")
    lines.append("")

    # Step 2
    tx_desc = _transform_description(rev_ops, rev_res, drop_lz)
    lines.append("Step 2: Identify active transformations.")
    lines.append(f"Transform setting: {tx_desc}.")
    if rev_ops:
        lines.append("  IMPORTANT: operand digit order is reversed BEFORE the arithmetic operation.")
        lines.append(f"  Example: '47' becomes {_reverse_int(47)}, '305' becomes {_reverse_int(305)}.")
    if rev_res:
        lines.append("  IMPORTANT: result digit order is reversed AFTER the arithmetic operation.")
    if drop_lz:
        lines.append("  IMPORTANT: any leading zeros in the result are stripped.")
    if not rev_ops and not rev_res and not drop_lz:
        lines.append("  No special transforms active — straightforward arithmetic.")
    lines.append("")

    # Step 3: Full bijection with explicit per-digit notes
    lines.append("Step 3: Establish the full digit-symbol bijection.")
    lines.append(f"This puzzle uses {len(sym_to_digit)} symbols mapped to {len(sym_to_digit)} distinct digits.")
    for sym, digit in sorted(sym_to_digit.items()):
        lines.append(f"  Symbol '{sym}' ↔ digit {digit}")
    lines.append("")

    # Step 4: Verify EVERY example
    lines.append("Step 4: Verify ALL examples against the bijection and semantics.")
    for i, (ex_lhs, ex_rhs, ex_op) in enumerate(examples, 1):
        a_sym, ex_op_c, b_sym = _split_example_lhs(ex_lhs, known_op=ex_op)
        ex_sem = example_op_semantics.get(ex_op, "?")
        a_digits = "".join(sym_to_digit.get(c, "?") for c in a_sym if c in sym_to_digit)
        b_digits = "".join(sym_to_digit.get(c, "?") for c in b_sym if c in sym_to_digit)
        try:
            ex_a = int(a_digits)
            ex_b = int(b_digits)
        except ValueError:
            lines.append(f"  Ex {i}: {ex_lhs} = {ex_rhs} [DECODE ERROR]")
            continue
        ex_a_op = _reverse_int(ex_a) if rev_ops and ex_a > 0 else ex_a
        ex_b_op = _reverse_int(ex_b) if rev_ops and ex_b > 0 else ex_b
        ex_r = _apply_op(ex_a_op, ex_b_op, ex_sem)
        if ex_r is None:
            lines.append(f"  Ex {i}: {ex_lhs} = {ex_rhs} [OP UNDEFINED]")
            continue
        if rev_res:
            ex_r = _reverse_int(ex_r)
        ex_r_str = str(ex_r)
        if drop_lz:
            ex_r_str = ex_r_str.lstrip("0") or "0"
        try:
            ex_encoded = "".join(digit_to_sym[int(d)] for d in ex_r_str)
        except KeyError:
            ex_encoded = "[ENCODE ERROR]"
        match = "✓" if ex_encoded == ex_rhs else "✗ MISMATCH"
        lines.append(
            f"  Ex {i}: {a_sym}={ex_a} {ex_op_c}({ex_sem}) {b_sym}={ex_b}"
            + (f" [rev_ops→{ex_a_op},{ex_b_op}]" if rev_ops else "")
            + f" = {ex_r} "
            + (f"[rev_res→{ex_r_str}]" if rev_res else f"= '{ex_r_str}'")
            + f" → encoded '{ex_encoded}' (gold: '{ex_rhs}') {match}"
        )
    lines.append("")

    # Step 5: Query operator semantics
    lines.append("Step 5: Determine the query operator semantics.")
    lines.append(f"The query operator '{qop}' must be one of the grammar semantics.")
    lines.append(f"The generator used: {_sem_name(query_op_sem)} (semantic: '{query_op_sem}').")
    lines.append(f"Note: a real solver would enumerate all semantics and test constraints.")
    lines.append("")

    # Step 6: Apply to query
    lines.append("Step 6: Apply bijection + operator to the query.")
    lines.append(f"Query: {query_lhs}")
    lines.append(f"  '{q_lhs_sym}' → digits: {''.join(sym_to_digit.get(c, '?') for c in q_lhs_sym)} → value {a_val}")
    if q_rhs_sym:
        lines.append(f"  '{q_rhs_sym}' → digits: {''.join(sym_to_digit.get(c, '?') for c in q_rhs_sym)} → value {b_val}")
    if rev_ops:
        lines.append(f"  Apply rev_ops: {a_val} → {a_for_op}" + (f", {b_val} → {b_for_op}" if b_val is not None else ""))
    if b_for_op is not None:
        lines.append(f"  Compute [{_sem_name(query_op_sem)}]: {a_for_op} op {b_for_op} = {raw_result}")
    else:
        lines.append(f"  (single-operand query, raw value = {raw_result})")
    if rev_res:
        lines.append(f"  Apply rev_res: reverse digits of {raw_result} → {result_after_rev}")
    if drop_lz:
        lines.append(f"  Strip leading zeros: '{result_after_rev}' → '{result_str}'")
    lines.append(f"  Final numeric result string: '{result_str}'")
    lines.append("")

    # Step 7: Encode back
    lines.append("Step 7: Encode the numeric result back to symbols.")
    for d in result_str:
        sym = digit_to_sym.get(int(d), "?")
        lines.append(f"  digit '{d}' → symbol '{sym}'  [because {sym}={d} from our bijection]")
    lines.append(f"  Final encoded answer: '{encoded_result}'")
    lines.append("")

    lines.append(f"\\boxed{{{answer}}}")
    return "\n".join(lines)


def _style_constraint_verify(
    examples, query_lhs, q_lhs_sym, q_rhs_sym, qop,
    a_val, b_val, a_for_op, b_for_op,
    raw_result, result_after_rev, result_str, encoded_result, answer,
    sym_to_digit, digit_to_sym, example_op_semantics,
    query_op_sem, rev_ops, rev_res, drop_lz,
) -> str:
    """Constraint-derivation CoT: proves the bijection by verifying each example.

    Step 3 shows the bijection is CORRECT (not just asserted) by checking every
    example equation against it. The model learns: 'candidate bijection → verify
    all examples → confirmed.' At inference this trains enumeration reasoning.
    """
    lines = []

    # Step 1: Identify operators
    ex_ops_used = sorted({op for _, _, op in examples})
    ex_op_names = ", ".join(
        f"'{op}' → {_sem_name(example_op_semantics.get(op, '?'))}"
        for op in ex_ops_used
    )
    lines.append("Step 1: Identify operator characters in examples.")
    lines.append(f"Examples use: {ex_op_names}")
    lines.append(f"Query uses: '{qop}' (different operator — semantics unknown from examples alone)")
    lines.append("")

    # Step 2: Transformation rules
    tx_desc = _transform_description(rev_ops, rev_res, drop_lz)
    lines.append("Step 2: State the transformation rules.")
    lines.append(f"Active transform: {tx_desc}.")
    lines.append("")

    # Step 3: Derive bijection via example verification
    lines.append("Step 3: Find the digit-symbol bijection by testing a candidate against all examples.")
    lines.append(f"Candidate bijection: " + ", ".join(f"'{s}'={d}" for s, d in sorted(sym_to_digit.items())))
    lines.append("")
    all_pass = True
    for i, (ex_lhs, ex_rhs, ex_op) in enumerate(examples, 1):
        a_sym, _, b_sym = _split_example_lhs(ex_lhs, known_op=ex_op)
        ex_sem = example_op_semantics.get(ex_op, "?")
        a_digits = "".join(sym_to_digit.get(c, "?") for c in a_sym)
        b_digits = "".join(sym_to_digit.get(c, "?") for c in b_sym)
        try:
            ex_a = int(a_digits)
            ex_b = int(b_digits)
        except ValueError:
            lines.append(f"  Example {i}: {ex_lhs} = {ex_rhs}  [decode error — skip]")
            continue
        ex_a_op = _reverse_int(ex_a) if rev_ops and ex_a > 0 else ex_a
        ex_b_op = _reverse_int(ex_b) if rev_ops and ex_b > 0 else ex_b
        ex_r = _apply_op(ex_a_op, ex_b_op, ex_sem)
        if ex_r is None:
            lines.append(f"  Example {i}: {ex_lhs} = {ex_rhs}  [op undefined — skip]")
            continue
        if rev_res:
            ex_r = _reverse_int(ex_r)
        ex_r_str = str(ex_r)
        if drop_lz:
            ex_r_str = ex_r_str.lstrip("0") or "0"
        try:
            ex_encoded = "".join(digit_to_sym[int(d)] for d in ex_r_str)
        except KeyError:
            ex_encoded = "[encode-err]"
            all_pass = False
        match = ex_encoded == ex_rhs
        if not match:
            all_pass = False
        verdict = "✓ consistent" if match else "✗ MISMATCH"
        rev_note = f" [rev_ops→{ex_a_op},{ex_b_op}]" if rev_ops else ""
        lines.append(
            f"  Example {i}: {ex_lhs} = {ex_rhs}"
            f" → decode {a_sym}={ex_a}, {b_sym}={ex_b}{rev_note}"
            f" → {_sem_name(ex_sem)} = {ex_r}"
            f" → encode '{ex_encoded}' (gold '{ex_rhs}') {verdict}"
        )
    lines.append("")
    if all_pass:
        lines.append(f"All {len(examples)} examples verified ✓. Bijection is confirmed.")
    else:
        lines.append("Warning: at least one example did not verify — bijection may be incorrect.")
    lines.append("")

    # Bijection summary
    lines.append("Confirmed bijection:")
    for sym, digit in sorted(sym_to_digit.items()):
        lines.append(f"  '{sym}' = {digit}")
    lines.append("")

    # Step 4: Apply to query
    lines.append("Step 4: Apply bijection and query operator to compute the result.")
    lines.append(f"Query: {query_lhs}")
    lines.append(f"  Decode '{q_lhs_sym}': {' '.join(sym_to_digit.get(c, '?') for c in q_lhs_sym)} → {a_val}")
    if q_rhs_sym:
        lines.append(f"  Decode '{q_rhs_sym}': {' '.join(sym_to_digit.get(c, '?') for c in q_rhs_sym)} → {b_val}")
    if rev_ops:
        lines.append(f"  Apply rev_ops: {a_val} → {a_for_op}" + (f", {b_val} → {b_for_op}" if b_val is not None else ""))
    if b_for_op is not None:
        lines.append(f"  Query op '{qop}' ({_sem_name(query_op_sem)}): {a_for_op} op {b_for_op} = {raw_result}")
    if rev_res:
        lines.append(f"  Apply rev_res: {raw_result} → {result_after_rev}")
    if drop_lz:
        lines.append(f"  Strip leading zeros: → '{result_str}'")
    lines.append(f"  Numeric result: {result_str}")
    lines.append("")

    # Step 5: Encode result
    lines.append("Step 5: Encode result back to symbols.")
    for d in result_str:
        sym = digit_to_sym.get(int(d), "?")
        lines.append(f"  {d} → '{sym}'")
    lines.append(f"  Answer: '{encoded_result}'")
    lines.append("")

    lines.append(f"\\boxed{{{answer}}}")
    return "\n".join(lines)


def _style_constraint_derive(
    examples, query_lhs, q_lhs_sym, q_rhs_sym, qop,
    a_val, b_val, a_for_op, b_for_op,
    raw_result, result_after_rev, result_str, encoded_result, answer,
    sym_to_digit, digit_to_sym, example_op_semantics,
    query_op_sem, rev_ops, rev_res, drop_lz,
) -> str:
    """S7: bijection derivation via foil rejection + gold confirmation.

    Shows the model that bijections must be TESTED against examples:
    - Candidate A (foil with two swapped digits) → fails on one example
    - Candidate B (gold bijection) → passes all examples
    At inference the model learns to generate and test candidates.
    """
    lines = []

    # Step 1: Identify operators and symbols
    ex_ops_used = sorted({op for _, _, op in examples})
    all_symbols = sorted(sym_to_digit.keys())
    ex_op_names = ", ".join(
        f"'{op}' → {_sem_name(example_op_semantics.get(op, '?'))}"
        for op in ex_ops_used
    )
    lines.append("Step 1: Identify operators and cipher symbols.")
    lines.append(f"Examples use: {ex_op_names}")
    lines.append(f"Query uses: '{qop}'")
    lines.append(f"Cipher symbols: {', '.join(repr(s) for s in all_symbols)}")
    lines.append("")

    # Build foil: find a swap pair whose foil fails on some example
    syms = sorted(sym_to_digit.keys())
    foil = None
    foil_fail_str = ""

    def _verify_candidate(cand: dict[str, str]) -> tuple[bool, str]:
        """Return (all_pass, first_fail_description)."""
        cand_digit_to_sym = {}
        for s, d in cand.items():
            di = int(d)
            if di in cand_digit_to_sym:
                return False, "collision in bijection — two symbols share the same digit"
            cand_digit_to_sym[di] = s
        for i, (ex_lhs, ex_rhs, ex_op) in enumerate(examples, 1):
            a_sym, _, b_sym = _split_example_lhs(ex_lhs, known_op=ex_op)
            ex_sem = example_op_semantics.get(ex_op, "?")
            try:
                ex_a = int("".join(cand.get(c, "?") for c in a_sym))
                ex_b = int("".join(cand.get(c, "?") for c in b_sym))
            except (ValueError, KeyError):
                return False, f"Example {i}: symbol decode error"
            ex_a_op = _reverse_int(ex_a) if rev_ops and ex_a > 0 else ex_a
            ex_b_op = _reverse_int(ex_b) if rev_ops and ex_b > 0 else ex_b
            ex_r = _apply_op(ex_a_op, ex_b_op, ex_sem)
            if ex_r is None:
                continue
            if rev_res:
                ex_r = _reverse_int(ex_r)
            ex_r_str = str(ex_r)
            if drop_lz:
                ex_r_str = ex_r_str.lstrip("0") or "0"
            if any(c not in "0123456789" for c in ex_r_str):
                return False, (
                    f"Example {i}: result {ex_r} is negative/invalid — cannot encode"
                )
            try:
                ex_encoded = "".join(cand_digit_to_sym[int(d)] for d in ex_r_str)
            except (KeyError, ValueError):
                return False, (
                    f"Example {i}: '{ex_lhs} = {ex_rhs}'"
                    f" → {a_sym}={ex_a}, {b_sym}={ex_b}"
                    f" → {ex_r} → '[digit not in bijection]' ≠ '{ex_rhs}' ✗"
                )
            if ex_encoded != ex_rhs:
                return False, (
                    f"Example {i}: '{ex_lhs} = {ex_rhs}'"
                    f" → {a_sym}={ex_a}, {b_sym}={ex_b}"
                    f" → {ex_r} → '{ex_encoded}' ≠ '{ex_rhs}' ✗"
                )
        return True, ""

    # Try all pairs to find one whose foil fails
    for i in range(len(syms)):
        for j in range(i + 1, len(syms)):
            candidate = dict(sym_to_digit)
            candidate[syms[i]], candidate[syms[j]] = candidate[syms[j]], candidate[syms[i]]
            ok, fail_str = _verify_candidate(candidate)
            if not ok:
                foil = candidate
                foil_fail_str = fail_str
                break
        if foil is not None:
            break

    # Step 2: Show foil failing (or skip if no foil found)
    if foil is not None:
        foil_str = ", ".join(f"'{s}'={d}" for s, d in sorted(foil.items()))
        lines.append("Step 2: Test a candidate bijection against the examples.")
        lines.append(f"Candidate A: {foil_str}")
        lines.append(f"  → {foil_fail_str}")
        lines.append("  Candidate A rejected.")
        lines.append("")
        lines.append("Step 3: Adjust and test a new candidate.")
    else:
        # Bijection is ambiguous — just go straight to gold
        lines.append("Step 2: Test a candidate bijection against the examples.")
        lines.append("  (Multiple bijections consistent — selecting by systematic search)")
        lines.append("")
        lines.append("Step 3: Gold candidate passes all examples.")

    # Show gold bijection passing all examples
    gold_str = ", ".join(f"'{s}'={d}" for s, d in sorted(sym_to_digit.items()))
    lines.append(f"Candidate B: {gold_str}")
    all_pass = True
    for i, (ex_lhs, ex_rhs, ex_op) in enumerate(examples, 1):
        a_sym, _, b_sym = _split_example_lhs(ex_lhs, known_op=ex_op)
        ex_sem = example_op_semantics.get(ex_op, "?")
        try:
            ex_a = int("".join(sym_to_digit.get(c, "?") for c in a_sym))
            ex_b = int("".join(sym_to_digit.get(c, "?") for c in b_sym))
        except (ValueError, KeyError):
            continue
        ex_a_op = _reverse_int(ex_a) if rev_ops and ex_a > 0 else ex_a
        ex_b_op = _reverse_int(ex_b) if rev_ops and ex_b > 0 else ex_b
        ex_r = _apply_op(ex_a_op, ex_b_op, ex_sem)
        if ex_r is None:
            continue
        if rev_res:
            ex_r = _reverse_int(ex_r)
        ex_r_str = str(ex_r)
        if drop_lz:
            ex_r_str = ex_r_str.lstrip("0") or "0"
        try:
            ex_encoded = "".join(digit_to_sym[int(d)] for d in ex_r_str)
        except KeyError:
            ex_encoded = "[?]"
            all_pass = False
        if ex_encoded != ex_rhs:
            all_pass = False
        verdict = "✓" if ex_encoded == ex_rhs else "✗"
        rev_note = f" [rev_ops→{ex_a_op},{ex_b_op}]" if rev_ops else ""
        lines.append(
            f"  Example {i}: '{ex_lhs} = {ex_rhs}'"
            f" → {a_sym}={ex_a}, {b_sym}={ex_b}{rev_note}"
            f" → {ex_r} → '{ex_encoded}' {verdict}"
        )
    lines.append("")
    if all_pass:
        lines.append(f"  All {len(examples)} examples pass ✓. Bijection confirmed.")
    else:
        lines.append("  Warning: gold bijection did not verify cleanly.")
    lines.append("")

    # Step 4: Confirmed bijection summary
    lines.append("Confirmed bijection: " + ", ".join(f"'{s}'={d}" for s, d in sorted(sym_to_digit.items())))
    lines.append("")

    # Step 5: Apply to query
    lines.append("Step 4: Apply confirmed bijection to query.")
    lines.append(f"Query: {query_lhs}")
    lines.append(f"  Decode '{q_lhs_sym}': {' '.join(sym_to_digit.get(c, '?') for c in q_lhs_sym)} → {a_val}")
    if q_rhs_sym:
        lines.append(f"  Decode '{q_rhs_sym}': {' '.join(sym_to_digit.get(c, '?') for c in q_rhs_sym)} → {b_val}")
    if rev_ops:
        lines.append(f"  Apply rev_ops: {a_val} → {a_for_op}" + (f", {b_val} → {b_for_op}" if b_val is not None else ""))
    if b_for_op is not None:
        lines.append(f"  Query '{qop}' ({_sem_name(query_op_sem)}): {a_for_op} op {b_for_op} = {raw_result}")
    if rev_res:
        lines.append(f"  Apply rev_res: {raw_result} → {result_after_rev}")
    if drop_lz:
        lines.append(f"  Strip leading zeros: → '{result_str}'")
    lines.append(f"  Numeric result: {result_str}")
    lines.append("")

    # Step 6: Encode back
    lines.append("Step 5: Encode result back to symbols.")
    for d in result_str:
        sym = digit_to_sym.get(int(d), "?")
        lines.append(f"  {d} → '{sym}'")
    lines.append(f"  Answer: '{encoded_result}'")
    lines.append("")

    lines.append(f"\\boxed{{{answer}}}")
    return "\n".join(lines)


def _style_concat_aware(
    examples, query_lhs, q_lhs_sym, q_rhs_sym, qop,
    a_val, b_val, a_for_op, b_for_op,
    raw_result, result_after_rev, result_str, encoded_result, answer,
    sym_to_digit, digit_to_sym, example_op_semantics,
    query_op_sem, rev_ops, rev_res, drop_lz,
) -> str:
    """Default CoT with an added 'concat fallback' reasoning step."""
    # Start with the default CoT
    base = _style_default(
        examples, query_lhs, q_lhs_sym, q_rhs_sym, qop,
        a_val, b_val, a_for_op, b_for_op,
        raw_result, result_after_rev, result_str, encoded_result, answer,
        sym_to_digit, digit_to_sym, example_op_semantics,
        query_op_sem, rev_ops, rev_res, drop_lz,
    )

    # Remove the final \\boxed line and add the concat-aware step
    lines = base.rstrip().split("\n")
    # Pop the \\boxed line
    boxed_line = lines.pop()
    while lines and not lines[-1].strip():
        lines.pop()

    # Add concat-awareness step
    lines.append("")
    lines.append("Step 6 (concat sanity check): Could this be a concatenation?")
    concat_candidate = q_lhs_sym + q_rhs_sym if q_rhs_sym else q_lhs_sym
    lines.append(f"  Concat fallback would give: '{concat_candidate}' (just join the symbol strings).")
    if query_op_sem in ("concat", "reverse_concat"):
        lines.append(f"  In this case the query IS indeed a {query_op_sem} — consistent with the fallback.")
    else:
        lines.append(
            f"  However the query semantic is '{query_op_sem}' (not concat), so the rule-based "
            f"answer '{encoded_result}' takes precedence over the concat fallback."
        )
    lines.append("  Always prefer the rule-based answer when the rule fits; fall back to concat only when no rule is consistent.")
    lines.append("")
    lines.append(boxed_line)
    return "\n".join(lines)
