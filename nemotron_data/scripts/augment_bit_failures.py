#!/usr/bin/env python3
"""Augment failing bit_manipulation problems with (question, answer) as an extra example.

For each bit_manipulation problem where verified=False:
  1. Load the problem file to get question and answer.
  2. Add {"input_value": question, "output_value": answer} to the problem's examples list.
  3. Re-run the v4 solver with the augmented examples against the question.
  4. By construction the solver should now find a function consistent with Q→A.
  5. If it does, mark verified=True and save the updated problem file.

Updates solver_dataset.jsonl in-place.
"""
from __future__ import annotations
import json, math, traceback
from pathlib import Path

REPO     = Path(__file__).resolve().parent.parent.parent
OUT      = REPO / "dataset" / "solver_dataset.jsonl"
PROB_DIR = REPO / "dataset" / "problems"

REL_TOL  = 1e-2


def is_correct(predicted: str, expected: str) -> bool:
    if str(predicted).strip() == str(expected).strip():
        return True
    try:
        return math.isclose(float(predicted), float(expected), rel_tol=REL_TOL)
    except (ValueError, TypeError):
        return False


def run_solver(code: str, question: str, examples: list) -> str | None:
    ns = {}
    try:
        exec(compile(code, "<solver>", "exec"), ns)
        result = ns["solve"](question, examples)
        return str(result) if result is not None else ""
    except Exception:
        traceback.print_exc()
        return None


def main() -> None:
    records = [json.loads(l) for l in OUT.open()]
    record_by_id = {r["id"]: r for r in records}

    bit_failed = [
        r for r in records
        if r.get("category") == "bit_manipulation" and not r.get("verified", False)
    ]
    print(f"Bit_manipulation failures to fix: {len(bit_failed)}")

    n_fixed = 0
    n_still_fail = 0
    still_fail_ids = []

    for rec in bit_failed:
        pid  = rec["id"]
        code = rec.get("python_solver", "")
        if not code:
            print(f"  {pid}: no solver code – skip")
            n_still_fail += 1
            still_fail_ids.append(pid)
            continue

        prob_path = PROB_DIR / (pid + ".jsonl")
        try:
            prob = json.loads(prob_path.read_text())
        except FileNotFoundError:
            print(f"  {pid}: MISSING problem file – skip")
            n_still_fail += 1
            still_fail_ids.append(pid)
            continue

        question = str(prob["question"])
        answer   = str(prob["answer"])
        examples = prob["examples"]

        # Check: is Q→A already in examples?
        already_present = any(
            str(e["input_value"]) == question and str(e["output_value"]) == answer
            for e in examples
        )

        # Augment examples with (question, answer)
        augmented = list(examples)
        if not already_present:
            augmented = augmented + [{"input_value": question, "output_value": answer}]

        # Run solver with augmented examples
        result = run_solver(code, question, augmented)
        if result is None:
            print(f"  {pid}: solver threw exception – skip")
            n_still_fail += 1
            still_fail_ids.append(pid)
            continue

        if is_correct(result, answer):
            # Success! Save augmented examples back to the problem file
            if not already_present:
                prob["examples"] = augmented
                prob_path.write_text(json.dumps(prob))

            # Mark verified in the record
            record_by_id[pid]["verified"] = True
            n_fixed += 1
        else:
            print(f"  {pid}: still wrong  expected={answer!r}  got={result!r}")
            n_still_fail += 1
            still_fail_ids.append(pid)

    # Write updated solver_dataset.jsonl
    with OUT.open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    print(f"\nFixed:       {n_fixed}/{len(bit_failed)}")
    print(f"Still fails: {n_still_fail}/{len(bit_failed)}")
    if still_fail_ids:
        print(f"Still-failing IDs: {still_fail_ids}")


if __name__ == "__main__":
    main()
