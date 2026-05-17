#!/usr/bin/env python3
"""Generate solver-verified CoT SFT dataset for real Kaggle training examples.

Reads data/real_answer_only.jsonl, runs solver_v2 on each puzzle, and writes
CoT traces for puzzles the solver can verify. Output contains solver-derived
reasoning chains ending in \\boxed{answer}.

Output: data/real_cot_d1.jsonl
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

_PLAN_ROOT = Path(__file__).resolve().parent.parent
if str(_PLAN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLAN_ROOT))
sys.path.insert(0, str(_PLAN_ROOT.parent))

from cryptag.solver_v2 import solve, Outcome  # noqa: E402
from cryptag.parse import parse_puzzle          # noqa: E402


_SEM_READABLE: dict[str, str] = {
    "add": "addition (a+b)",
    "sub": "subtraction (a-b)",
    "abs_diff": "absolute difference |a-b|",
    "rev_sub": "reversed subtraction (b-a)",
    "mul": "multiplication (a×b)",
    "floordiv": "floor division (a÷b)",
    "mod": "modulo (a mod b)",
    "concat": "concatenation (digits of a followed by digits of b)",
    "reverse_concat": "reverse-concatenation (digits of b then a)",
    "add+1": "addition plus 1 (a+b+1)",
    "add-1": "addition minus 1 (a+b-1)",
    "sub+1": "subtraction plus 1 (a-b+1)",
    "sub-1": "subtraction minus 1 (a-b-1)",
    "mul+1": "multiplication plus 1 (a×b+1)",
    "mul-1": "multiplication minus 1 (a×b-1)",
    "min": "minimum of a,b",
    "max": "maximum of a,b",
    "lt": "less-than comparison (1 if a<b else 0)",
    "gt": "greater-than comparison (1 if a>b else 0)",
}


def _sem(s: str) -> str:
    return _SEM_READABLE.get(s, s)


def build_cot(puzzle: dict, result, query_op_char: str) -> str:
    """Build a CoT reasoning trace from a solver-verified result."""
    rule = result.rule
    dm = result.digit_map  # symbol → int
    answer = result.answer

    rev_ops = rule.get("rev_ops", False)
    rev_res = rule.get("rev_res", False)
    drop_lz = rule.get("drop_lz", False)
    op_sem_ex = rule.get("op_sem_examples", {})
    qsem = rule.get("qop_sem", "add")

    # Summarise the bijection
    bijection_str = ", ".join(f"`{sym}`→{d}" for sym, d in sorted(dm.items()))

    # Summarise example operator rules
    if op_sem_ex:
        op_rule_str = "; ".join(
            f"operator `{op}` = {_sem(sem)}" for op, sem in sorted(op_sem_ex.items())
        )
    else:
        op_rule_str = "standard arithmetic"

    # Transforms
    tx_parts = []
    if rev_ops:
        tx_parts.append("operands are digit-reversed before applying the operator")
    if rev_res:
        tx_parts.append("the result is digit-reversed")
    if drop_lz:
        tx_parts.append("leading zeros are dropped from multi-digit results")
    tx_str = ("; ".join(tx_parts)) if tx_parts else "no additional transforms"

    lines = [
        "Let me solve this cryptarithm puzzle step by step.",
        "",
        "**Step 1: Identify the symbols.**",
        f"The symbols in this puzzle map to digits: {bijection_str}.",
        "",
        "**Step 2: Determine the operator rule.**",
        f"Testing different operator semantics against the example equations, the consistent rule is: {op_rule_str}.",
        f"Additional transforms: {tx_str}.",
        "",
        "**Step 3: Verify the rule against examples.**",
        "With this bijection and operator rule, all example equations hold.",
        "",
        f"**Step 4: Apply to the query.**",
        f"Substituting the symbol values into the query expression using the operator `{query_op_char}` = {_sem(qsem)}, "
        f"and encoding the result back through the symbol mapping gives: **{answer}**.",
        "",
        f"\\boxed{{{answer}}}",
    ]
    return "\n".join(lines)


def main():
    in_path  = _PLAN_ROOT / "data" / "real_answer_only.jsonl"
    out_path = _PLAN_ROOT / "data" / "real_cot_d1.jsonl"

    puzzles = []
    with in_path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                puzzles.append(json.loads(line))

    print(f"Loaded {len(puzzles)} real puzzles from {in_path}")

    verified = 0
    skipped  = 0
    errors   = 0

    with out_path.open("w") as fout:
        for i, puzzle in enumerate(puzzles):
            t0 = time.monotonic()
            try:
                result = solve(puzzle["prompt"], time_budget_s=10.0)
            except Exception as e:
                errors += 1
                print(f"  ERROR {puzzle['id']}: {e}")
                continue

            elapsed = time.monotonic() - t0

            if result.answer != puzzle["answer"]:
                skipped += 1
                continue

            if result.rule is None or result.digit_map is None:
                skipped += 1
                continue

            # Extract query operator from parsed puzzle
            try:
                p = parse_puzzle(puzzle["prompt"])
                query_op_char = p.query.operator or "?"
            except Exception:
                query_op_char = "?"

            try:
                cot = build_cot(puzzle, result, query_op_char)
            except Exception as e:
                errors += 1
                print(f"  CoT build error {puzzle['id']}: {e}")
                continue

            record = {
                "id": puzzle["id"],
                "prompt": puzzle["prompt"],
                "completion": cot,
                "answer": puzzle["answer"],
                "style": "solver_verified_default_cot",
            }
            fout.write(json.dumps(record) + "\n")
            verified += 1
            print(f"  [{i+1}/{len(puzzles)}] {puzzle['id'][:8]} "
                  f"outcome={result.outcome.value} elapsed={elapsed:.1f}s → verified ({verified} total)")

    print(f"\nResult: {verified} verified, {skipped} skipped, {errors} errors → {out_path}")
    if verified == 0:
        print("WARNING: no solver-verified examples — D1 dataset is empty.")


if __name__ == "__main__":
    main()
