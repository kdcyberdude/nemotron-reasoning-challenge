#!/usr/bin/env python3
"""
Test a problem's Python solver against every example input/output
and against the final question/answer.

Usage:
    python test_solver.py <problem_id> [--verbose]
    python test_solver.py 0133bcec
    python test_solver.py 0133bcec --verbose
"""

import json
import math
import sys
import os

PROBLEMS_DIR = os.path.join(os.path.dirname(__file__), "../../dataset/problems")
SOLVER_DATASET = os.path.join(os.path.dirname(__file__), "../../dataset/solver_dataset.jsonl")

REL_TOL = 1e-2  # competition grading tolerance: exact string match OR rel_tol=1e-2


def is_correct(predicted: str, expected: str) -> bool:
    """Return True if predicted matches expected as string or within rel_tol=1e-2."""
    if str(predicted).strip() == str(expected).strip():
        return True
    try:
        return math.isclose(float(predicted), float(expected), rel_tol=REL_TOL)
    except (ValueError, TypeError):
        return False


def load_problem(problem_id: str) -> dict:
    path = os.path.join(PROBLEMS_DIR, f"{problem_id}.jsonl")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Problem file not found: {path}")
    with open(path) as f:
        return json.loads(f.read().strip())


def load_solver(problem_id: str) -> dict | None:
    with open(SOLVER_DATASET) as f:
        for line in f:
            record = json.loads(line)
            if record["id"] == problem_id:
                return record
    return None


def run_solver(solver_code: str, question: str, examples: list) -> str:
    ns: dict = {}
    exec(solver_code, ns)  # noqa: S102
    return ns["solve"](question, examples)


def print_separator(char: str = "-", width: int = 70) -> None:
    print(char * width)


def test_problem(problem_id: str, verbose: bool = False) -> None:
    # ── Load problem ──────────────────────────────────────────────────────
    problem = load_problem(problem_id)
    category = problem["category"]
    question = str(problem["question"])
    answer = str(problem["answer"])
    examples = problem["examples"]

    # ── Load solver ───────────────────────────────────────────────────────
    solver_record = load_solver(problem_id)
    if solver_record is None:
        print(f"No solver found in solver_dataset.jsonl for problem {problem_id}")
        sys.exit(1)

    solver_code = solver_record["python_solver"]
    solver_method = solver_record.get("method", "unknown")
    solver_verified = solver_record.get("verified", False)

    # ── Header ────────────────────────────────────────────────────────────
    print_separator("=")
    print(f"Problem ID  : {problem_id}")
    print(f"Category    : {category}")
    print(f"Method      : {solver_method}")
    print(f"Pre-verified: {solver_verified}")
    print_separator("=")

    # ── Verbose: print solver source ───────────────────────────────────────
    if verbose:
        print("\nSOLVER SOURCE:")
        print_separator()
        for line in solver_code.splitlines():
            print(f"  {line}")
        print_separator()

    # ── Problem prompt ─────────────────────────────────────────────────────
    print("\nPROMPT (from problem file):")
    print_separator()
    for line in problem["prompt"].split("\n"):
        print(f"  {line}")
    print_separator()

    # ── Verbose: print the shared examples list once ───────────────────────
    if verbose:
        print("\nEXAMPLES LIST (passed identically to every solve() call):")
        print_separator()
        for i, ex in enumerate(examples):
            print(f"  [{i}] input_value={ex['input_value']!r}  output_value={ex['output_value']!r}")
        print_separator()

    # ── Run solver on each example ─────────────────────────────────────────
    print(f"\nEXAMPLE VERIFICATION  ({len(examples)} examples, same examples passed to every call)\n")
    print(f"  {'Input':<20}  {'Expected':<20}  {'Got':<20}  Result")
    print(f"  {'-'*20}  {'-'*20}  {'-'*20}  ------")

    example_passes = 0
    for ex in examples:
        inp = str(ex["input_value"])
        expected_out = str(ex["output_value"])
        if verbose:
            print(f"\n  >> solve(question={inp!r}, examples=[... {len(examples)} items ...])")
        try:
            got = run_solver(solver_code, inp, examples)
        except Exception as e:
            got = f"ERROR: {e}"
        passed = is_correct(str(got), expected_out)
        if passed:
            example_passes += 1
        status = "PASS" if passed else "FAIL"
        if verbose:
            print(f"     returned  : {got!r}")
            print(f"     expected  : {expected_out!r}")
            print(f"     result    : {status}")
        else:
            print(f"  {inp:<20}  {expected_out:<20}  {got:<20}  {status}")

    if verbose:
        print()
        print(f"  {'Input':<20}  {'Expected':<20}  {'Got':<20}  Result")
        print(f"  {'-'*20}  {'-'*20}  {'-'*20}  ------")
        for ex in examples:
            inp = str(ex["input_value"])
            expected_out = str(ex["output_value"])
            got = run_solver(solver_code, inp, examples)
            passed = is_correct(str(got), expected_out)
            print(f"  {inp:<20}  {expected_out:<20}  {got:<20}  {'PASS' if passed else 'FAIL'}")

    # ── Run solver on the question ─────────────────────────────────────────
    print(f"\nQUESTION VERIFICATION\n")
    if verbose:
        print(f"  >> solve(question={question!r}, examples=[... {len(examples)} items ...])")
    try:
        got_answer = run_solver(solver_code, question, examples)
    except Exception as e:
        got_answer = f"ERROR: {e}"

    q_passed = is_correct(str(got_answer), answer)
    if verbose:
        print(f"     returned  : {got_answer!r}")
        print(f"     expected  : {answer!r}")
        print(f"     result    : {'PASS' if q_passed else 'FAIL'}")
        print()
    print(f"  Question : {question}")
    print(f"  Expected : {answer}")
    print(f"  Got      : {got_answer}")
    print(f"  Result   : {'PASS' if q_passed else 'FAIL'}")

    # ── Summary ───────────────────────────────────────────────────────────
    print_separator("=")
    total = len(examples) + 1
    passes = example_passes + int(q_passed)
    print(f"SUMMARY: {passes}/{total} passed  "
          f"(examples {example_passes}/{len(examples)}, question {'1/1' if q_passed else '0/1'})")
    print_separator("=")


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args or len(args) > 2:
        print("Usage: python test_solver.py <problem_id> [--verbose]")
        sys.exit(1)
    problem_id = args[0]
    verbose = "--verbose" in args
    test_problem(problem_id, verbose=verbose)
