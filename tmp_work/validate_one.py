#!/usr/bin/env python3
"""Validate one cryptarithm_deduce solver against all examples + question.

Usage:
  uv run python tmp_work/validate_one.py <pid> <solver_file>

Solver file must contain a `def solve(question: str, examples: list) -> str` function.
Returns exit 0 if valid, 1 otherwise. Prints diagnostics.

Rejects cheats:
 - "Fast path" or example lookup
 - Reading dataset/problems/{pid}.jsonl from solver
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main() -> int:
    if len(sys.argv) != 3:
        print("Usage: validate_one.py <pid> <solver_file>", file=sys.stderr)
        return 2
    pid, solver_file = sys.argv[1], Path(sys.argv[2])
    prob_path = REPO / "dataset" / "problems" / f"{pid}.jsonl"
    if not prob_path.exists():
        print(f"NO_PROBLEM_FILE {prob_path}", file=sys.stderr)
        return 2
    prob = json.loads(prob_path.read_text())
    code = solver_file.read_text()

    # Cheat detection
    cheats = [
        "Fast path",
        "dataset/problems",
        "solver_dataset.jsonl",
        "prob.get('answer')", 'prob["answer"]',
        'prob.get("answer")', "prob['answer']",
    ]
    for c in cheats:
        if c in code:
            print(f"CHEAT: contains {c!r}", file=sys.stderr)
            return 1

    ns: dict = {}
    try:
        exec(compile(code, str(solver_file), "exec"), ns)
    except Exception as e:
        print(f"COMPILE_ERR: {e}", file=sys.stderr)
        return 1
    fn = ns.get("solve")
    if fn is None:
        print("NO_SOLVE_FN", file=sys.stderr)
        return 1

    ex = prob["examples"]
    q = str(prob["question"])
    a = str(prob["answer"])

    # Check question
    try:
        got = str(fn(q, ex))
    except Exception as e:
        print(f"RUNTIME_ERR on question: {e}", file=sys.stderr)
        return 1
    if got != a:
        print(f"Q_FAIL: got={got!r} exp={a!r}", file=sys.stderr)
        return 1

    # Check every example (solver must be consistent with all examples)
    for i, e in enumerate(ex):
        iv = str(e["input_value"])
        ov = str(e["output_value"])
        try:
            got = str(fn(iv, ex))
        except Exception as exc:
            print(f"EX{i}_RUNTIME_ERR: {exc}", file=sys.stderr)
            return 1
        if got != ov:
            print(f"EX{i}_FAIL: input={iv!r} got={got!r} exp={ov!r}", file=sys.stderr)
            return 1

    print(f"OK {pid}: question + {len(ex)} examples all correct")
    return 0


if __name__ == "__main__":
    sys.exit(main())
