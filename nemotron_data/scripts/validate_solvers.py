#!/usr/bin/env python3
"""Validate all python_solver functions against examples + main question.

For each problem:
  - run solve(ex['input_value'], examples) for every example → must match ex['output_value']
  - run solve(problem['question'], examples)              → must match problem['answer']
  verified = True iff ALL pass with no exception/timeout.

Updates solver_dataset.jsonl in-place with new verified column.
"""
from __future__ import annotations
import json, sys, time, traceback, math
from pathlib import Path
from multiprocessing import Pool

REPO = Path(__file__).resolve().parent.parent.parent
OUT  = REPO / "dataset" / "solver_dataset.jsonl"
PROB_DIR = REPO / "dataset" / "problems"

TIMEOUT = 5.0   # seconds per solve() call

REL_TOL = 1e-2  # competition grading tolerance: exact string match OR rel_tol=1e-2


def is_correct(predicted: str, expected: str) -> bool:
    """Return True if predicted matches expected as string or within rel_tol=1e-2."""
    if str(predicted).strip() == str(expected).strip():
        return True
    try:
        return math.isclose(float(predicted), float(expected), rel_tol=REL_TOL)
    except (ValueError, TypeError):
        return False


def _run_solver(code: str, question: str, examples: list) -> str | None:
    """Execute solver code and call solve(question, examples). Returns result or None on error."""
    ns = {}
    try:
        exec(compile(code, "<solver>", "exec"), ns)
        result = ns["solve"](question, examples)
        return str(result) if result is not None else ""
    except Exception:
        return None


def _validate_one(args: tuple) -> tuple[str, bool, dict]:
    """Returns (id, verified, stats) where stats has counts per test type."""
    rec, prob = args
    pid = rec["id"]
    code = rec.get("python_solver", "")
    if not code:
        return pid, False, {"ex_pass": 0, "ex_fail": 0, "ex_err": 0, "q_pass": False}

    examples = prob["examples"]
    question = prob["question"]
    answer   = str(prob["answer"])

    ex_pass = ex_fail = ex_err = 0
    for ex in examples:
        q_ex = ex["input_value"]
        a_ex = str(ex["output_value"])
        t0 = time.monotonic()
        try:
            ns = {}
            exec(compile(code, "<solver>", "exec"), ns)
            result = ns["solve"](q_ex, examples)
            elapsed = time.monotonic() - t0
            if elapsed > TIMEOUT:
                ex_err += 1
            elif is_correct(str(result), a_ex):
                ex_pass += 1
            else:
                ex_fail += 1
        except Exception:
            ex_err += 1

    # Main question
    q_pass = False
    try:
        ns = {}
        exec(compile(code, "<solver>", "exec"), ns)
        result = ns["solve"](question, examples)
        q_pass = is_correct(str(result), answer)
    except Exception:
        pass

    verified = (ex_fail == 0 and ex_err == 0 and q_pass)
    return pid, verified, {"ex_pass": ex_pass, "ex_fail": ex_fail, "ex_err": ex_err, "q_pass": q_pass}


def main():
    records = [json.loads(l) for l in OUT.open()]
    record_by_id = {r["id"]: r for r in records}

    # Load all problem files
    all_args = []
    for rec in records:
        prob_path = PROB_DIR / (rec["id"] + ".jsonl")
        try:
            prob = json.loads(prob_path.read_text())
            all_args.append((rec, prob))
        except FileNotFoundError:
            print(f"MISSING problem file: {rec['id']}", flush=True)

    print(f"Validating {len(all_args)} problems with {TIMEOUT}s timeout per call...", flush=True)

    workers = 48
    n_done = 0
    n_verified = 0
    n_ex_all_pass = 0
    n_q_pass = 0
    ex_fail_total = ex_err_total = 0
    t0 = time.monotonic()

    with Pool(workers) as pool:
        for pid, verified, stats in pool.imap_unordered(_validate_one, all_args, chunksize=4):
            n_done += 1
            record_by_id[pid]["verified"] = verified
            if verified:
                n_verified += 1
            if stats["ex_fail"] == 0 and stats["ex_err"] == 0:
                n_ex_all_pass += 1
            if stats["q_pass"]:
                n_q_pass += 1
            ex_fail_total += stats["ex_fail"]
            ex_err_total  += stats["ex_err"]

            if n_done % 500 == 0:
                elapsed = time.monotonic() - t0
                pct = 100 * n_verified / n_done
                print(f"  [{n_done}/{len(all_args)}] verified={n_verified} ({pct:.1f}%), "
                      f"q_pass={n_q_pass}, ex_fail={ex_fail_total}, ex_err={ex_err_total}, "
                      f"elapsed={elapsed:.0f}s", flush=True)

    # Write back
    with OUT.open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    elapsed = time.monotonic() - t0
    print(f"\nDone in {elapsed:.0f}s", flush=True)
    print(f"Verified (all tests pass): {n_verified}/{len(all_args)}", flush=True)
    print(f"Examples all-pass: {n_ex_all_pass}/{len(all_args)}", flush=True)
    print(f"Question pass:     {n_q_pass}/{len(all_args)}", flush=True)
    print(f"Example failures:  {ex_fail_total}", flush=True)
    print(f"Example errors:    {ex_err_total}", flush=True)

    # Per-category breakdown
    from collections import defaultdict
    cat_stats: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for r in records:
        c = r.get("category", "unknown")
        cat_stats[c][0] += 1
        cat_stats[c][1] += int(r.get("verified", False))
    print("\nPer-category:")
    print(f"  {'Category':<35} {'Verified':>8}  {'Total':>6}  {'%':>6}")
    print(f"  {'-'*35}  {'-'*8}  {'-'*6}  {'-'*6}")
    for c, (total, ok) in sorted(cat_stats.items()):
        pct = 100 * ok / total if total else 0
        print(f"  {c:<35}  {ok:>8}  {total:>6}  {pct:>5.1f}%")
    print(f"  {'-'*35}  {'-'*8}  {'-'*6}  {'-'*6}")
    grand_total = sum(t for t, _ in cat_stats.values())
    grand_ok    = sum(ok for _, ok in cat_stats.values())
    print(f"  {'TOTAL':<35}  {grand_ok:>8}  {grand_total:>6}  {100*grand_ok/grand_total if grand_total else 0:>5.1f}%")


if __name__ == "__main__":
    main()
