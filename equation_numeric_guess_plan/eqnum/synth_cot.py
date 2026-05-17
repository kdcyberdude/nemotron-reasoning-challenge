"""Construct deterministic chain-of-thought reasoning traces for synth puzzles.

For DEDUCE puzzles: we know the operator_family, so we can build a perfect trace
that checks each example against the known rule, verifies consistency, and applies
the rule to the probe.

For GUESS puzzles: the probe operator has no examples. We emit a short reasoning
trace that acknowledges the missing context and provides the answer directly.

The trace ends with \\boxed{answer} so the existing eval extractor works unchanged.

Usage:
    from .synth_cot import make_cot_trace
    puzzle = {...}  # synth puzzle dict
    trace = make_cot_trace(puzzle)
    puzzle["reasoning"] = trace
"""
from __future__ import annotations

from .grammar import FAMILIES

# ── Human-readable rule descriptions for each family ────────────────────────

_RULE_DESC = {
    "concat":              "string concatenation of A and B (e.g. '06' ★ '11' = '0611')",
    "concat_int":          "integer value of concatenating A and B as digit strings (e.g. 6 ★ 11 = 611)",
    "reverse_concat":      "string concatenation of B and A (e.g. '06' ★ '11' = '1106')",
    "reverse_concat_int":  "integer value of concatenating B and A (e.g. 6 ★ 11 = 1106)",
    "add":                 "arithmetic addition A + B",
    "sub":                 "arithmetic subtraction A - B",
    "rsub":                "arithmetic subtraction B - A (reversed)",
    "mul":                 "arithmetic multiplication A × B",
    "abs_diff":            "absolute difference |A - B|",
    "signed_diff":         "signed difference A - B (same as sub)",
    "floordiv_safe":       "integer floor division A ÷ B",
    "mod_safe":            "remainder A mod B",
    "digit_xor":           "bitwise XOR of integer values A XOR B",
    "sum_mod10":           "sum modulo 10: (A + B) mod 10",
    "pairwise_sum":        "digit-wise sum mod 10 of zero-padded 2-digit operands (e.g. '06'★'11' → (0+1)(6+1) = '17')",
    "pairwise_diff":       "digit-wise absolute difference of zero-padded 2-digit operands",
}

# ── Verification step formatter ──────────────────────────────────────────────

def _verify_step(family: str, a: str, b: str, symbol: str, rhs: str) -> str:
    """Return a one-line verification showing the calculation."""
    lhs = f"{a}{symbol}{b}"
    if family == "concat":
        return f"  {lhs} = '{a}' + '{b}' = '{a}{b}' = {rhs}"
    if family == "concat_int":
        return f"  {lhs} = int('{a}' + '{b}') = int('{a}{b}') = {rhs}"
    if family == "reverse_concat":
        return f"  {lhs} = '{b}' + '{a}' = '{b}{a}' = {rhs}"
    if family == "reverse_concat_int":
        return f"  {lhs} = int('{b}' + '{a}') = int('{b}{a}') = {rhs}"
    if family == "add":
        return f"  {lhs} = {int(a)} + {int(b)} = {rhs}"
    if family == "sub":
        return f"  {lhs} = {int(a)} - {int(b)} = {rhs}"
    if family == "rsub":
        return f"  {lhs} = {int(b)} - {int(a)} = {rhs}"
    if family == "mul":
        return f"  {lhs} = {int(a)} × {int(b)} = {rhs}"
    if family == "abs_diff":
        return f"  {lhs} = |{int(a)} - {int(b)}| = {rhs}"
    if family == "signed_diff":
        return f"  {lhs} = {int(a)} - {int(b)} = {rhs}"
    if family == "floordiv_safe":
        return f"  {lhs} = {int(a)} ÷ {int(b)} = {rhs}"
    if family == "mod_safe":
        return f"  {lhs} = {int(a)} mod {int(b)} = {rhs}"
    if family == "digit_xor":
        return f"  {lhs} = {int(a)} XOR {int(b)} = {rhs}"
    if family == "sum_mod10":
        return f"  {lhs} = ({int(a)} + {int(b)}) mod 10 = {rhs}"
    if family == "pairwise_sum":
        a2, b2 = f"{int(a):02d}", f"{int(b):02d}"
        digs = "".join(str((int(da) + int(db)) % 10) for da, db in zip(a2, b2))
        return f"  {lhs}: digit-wise (mod-10 sum) of '{a2}' and '{b2}' → '{digs}' = {rhs}"
    if family == "pairwise_diff":
        a2, b2 = f"{int(a):02d}", f"{int(b):02d}"
        digs = "".join(str(abs(int(da) - int(db))) for da, db in zip(a2, b2))
        return f"  {lhs}: digit-wise |difference| of '{a2}' and '{b2}' → '{digs}' = {rhs}"
    return f"  {lhs} = {rhs}"


# ── Probe application formatter ───────────────────────────────────────────────

def _apply_step(family: str, a: str, b: str, symbol: str, answer: str) -> str:
    """Return a one-line application of the rule to the probe operands."""
    lhs = f"{a}{symbol}{b}"
    if family == "concat":
        return f"{lhs} = '{a}' + '{b}' = '{a}{b}' = {answer}"
    if family == "concat_int":
        return f"{lhs} = int('{a}' + '{b}') = int('{a}{b}') = {answer}"
    if family == "reverse_concat":
        return f"{lhs} = '{b}' + '{a}' = '{b}{a}' = {answer}"
    if family == "reverse_concat_int":
        return f"{lhs} = int('{b}' + '{a}') = int('{b}{a}') = {answer}"
    if family == "add":
        return f"{lhs} = {int(a)} + {int(b)} = {answer}"
    if family == "sub":
        return f"{lhs} = {int(a)} - {int(b)} = {answer}"
    if family == "rsub":
        return f"{lhs} = {int(b)} - {int(a)} = {answer}"
    if family == "mul":
        return f"{lhs} = {int(a)} × {int(b)} = {answer}"
    if family == "abs_diff":
        return f"{lhs} = |{int(a)} - {int(b)}| = {answer}"
    if family == "signed_diff":
        return f"{lhs} = {int(a)} - {int(b)} = {answer}"
    if family == "floordiv_safe":
        return f"{lhs} = {int(a)} ÷ {int(b)} = {answer}"
    if family == "mod_safe":
        return f"{lhs} = {int(a)} mod {int(b)} = {answer}"
    if family == "digit_xor":
        return f"{lhs} = {int(a)} XOR {int(b)} = {answer}"
    if family == "sum_mod10":
        return f"{lhs} = ({int(a)} + {int(b)}) mod 10 = {answer}"
    if family == "pairwise_sum":
        a2, b2 = f"{int(a):02d}", f"{int(b):02d}"
        return f"{lhs}: digit-wise (mod-10 sum) of '{a2}' and '{b2}' = {answer}"
    if family == "pairwise_diff":
        a2, b2 = f"{int(a):02d}", f"{int(b):02d}"
        return f"{lhs}: digit-wise |difference| of '{a2}' and '{b2}' = {answer}"
    return f"{lhs} = {answer}"


# ── Main entry point ─────────────────────────────────────────────────────────

def make_cot_trace(puzzle: dict) -> str:
    """Build a CoT reasoning trace for a synth puzzle.

    Returns a string (without trailing newline) that should be used as the
    assistant response: '<reasoning>\\n\\boxed{answer}'.

    For DEDUCE puzzles: shows hypothesis testing + verification on examples.
    For GUESS puzzles: acknowledges missing evidence, states answer directly.
    """
    family = puzzle["operator_family"]
    subtype = puzzle.get("subtype", "deduce")
    symbol = puzzle["probe_operator"]
    probe_a, probe_b = str(puzzle["probe_operands"][0]), str(puzzle["probe_operands"][1])
    answer = str(puzzle["answer"])
    examples = puzzle.get("examples", [])

    # Filter to examples that use the probe operator (relevant for deduce mode)
    probe_examples = [e for e in examples if e.get("operator") == symbol]

    if subtype == "guess" or not probe_examples:
        # No examples of the probe operator — cannot derive the rule
        lines = [
            f"I need to find the result of: {probe_a}{symbol}{probe_b}",
            f"However, the operator '{symbol}' does not appear in any of the provided examples.",
            "Without examples showing how this operator behaves, I cannot derive its rule from context.",
            f"Based on available information, my best estimate is: {answer}",
        ]
        return "\n".join(lines) + f"\n\\boxed{{{answer}}}"

    # Deduce mode: build hypothesis-verification trace
    rule_desc = _RULE_DESC.get(family, f"the rule: A{symbol}B = {family}(A,B)")

    lines = [f"I need to find the result of: {probe_a}{symbol}{probe_b}"]
    lines.append(f"Let me examine the {len(probe_examples)} example(s) involving operator '{symbol}':")

    # Show verification of each probe-operator example
    for ex in probe_examples:
        a, b, rhs = str(ex["operands"][0]), str(ex["operands"][1]), str(ex["rhs"])
        lines.append(_verify_step(family, a, b, symbol, rhs))

    lines.append(f"The rule for '{symbol}' is consistent with {rule_desc}.")
    lines.append(f"Applying to {probe_a}{symbol}{probe_b}:")
    lines.append(_apply_step(family, probe_a, probe_b, symbol, answer))

    return "\n".join(lines) + f"\n\\boxed{{{answer}}}"


def main() -> None:
    """CLI: read synth JSONL, add 'reasoning' field, write to output."""
    import argparse, json
    from pathlib import Path

    ap = argparse.ArgumentParser(description="Add CoT reasoning traces to synth JSONL.")
    ap.add_argument("--in", dest="inp", required=True, help="Input synth JSONL")
    ap.add_argument("--out", required=True, help="Output JSONL with 'reasoning' field added")
    args = ap.parse_args()

    n_ok, n_fail = 0, 0
    with open(args.inp) as fin, open(args.out, "w") as fout:
        for line in fin:
            puzzle = json.loads(line)
            try:
                puzzle["reasoning"] = make_cot_trace(puzzle)
                fout.write(json.dumps(puzzle) + "\n")
                n_ok += 1
            except Exception as e:
                puzzle["reasoning"] = f"\\boxed{{{puzzle['answer']}}}"
                fout.write(json.dumps(puzzle) + "\n")
                n_fail += 1

    print(f"Wrote {n_ok} puzzles with CoT traces; {n_fail} fell back to answer-only.")
    if n_ok > 0:
        import random
        sample_lines = Path(args.out).read_text().splitlines()
        sample = json.loads(random.choice(sample_lines))
        print(f"\nSample ({sample['subtype']}, family={sample['operator_family']}):")
        print(f"  Probe: {sample['probe_lhs']} = ? (gold={sample['answer']})")
        print(f"  Reasoning:\n{sample['reasoning']}")


if __name__ == "__main__":
    main()
