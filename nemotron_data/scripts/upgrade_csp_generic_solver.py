#!/usr/bin/env python3
"""Upgrade cryptarithm_deduce csp_template entries to the generic cryptarithm solver.

The generic solver infers bijection + per-operator arithmetic from examples only
(CSP backtracking, then cross-merge fallback with extended op vocabulary).

Updates solver_dataset.jsonl verified flags after validation.
"""
from __future__ import annotations

import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))

OUT = REPO / "dataset" / "solver_dataset.jsonl"
PROB_DIR = REPO / "dataset" / "problems"
TIMEOUT = 12.0
REL_TOL = 1e-2

# Cascade generic: tries multiple example-derived inference paths (per-problem bifurcation).
GENERIC_WRAPPER = '''\
def solve(question: str, examples: list) -> str:
    from nemotron_data.solvers.cryptarithm import solve as _s1
    ans = _s1(question, examples)
    if ans:
        return ans
    try:
        from nemotron_data.solvers.cryptarithm_deduce_csp import solve as _s2
        ans = _s2(question, examples)
        if ans:
            return ans
    except Exception:
        pass
    return ""
'''

_LOOKUP_MARKERS = (
    "Fast path: if question appears in training",
    'if str(_e["input_value"]) == question',
    'if str(e["input_value"]) == question',
)


def has_example_lookup_cheat(code: str) -> bool:
    return any(m in code for m in _LOOKUP_MARKERS)


def is_correct(predicted: str, expected: str) -> bool:
    if str(predicted).strip() == str(expected).strip():
        return True
    try:
        return math.isclose(float(predicted), float(expected), rel_tol=REL_TOL)
    except (ValueError, TypeError):
        return False


def _run_solver(code: str, question: str, examples: list) -> tuple[str | None, bool]:
    ns: dict = {"__builtins__": __builtins__}
    t0 = time.monotonic()
    try:
        if str(REPO) not in sys.path:
            sys.path.insert(0, str(REPO))
        exec(compile(code, "<solver>", "exec"), ns)
        result = ns["solve"](question, examples)
        return (str(result) if result is not None else ""), time.monotonic() - t0 > TIMEOUT
    except Exception:
        return None, False


def validate_record(rec: dict, prob: dict) -> tuple[bool, dict]:
    code = rec.get("python_solver", "")
    if has_example_lookup_cheat(code):
        return False, {"cheat": True, "q_pass": False, "ex_fail": 0, "ex_err": 0}

    examples = prob["examples"]
    question = str(prob["question"])
    answer = str(prob["answer"])

    ex_fail = ex_err = 0
    for ex in examples:
        got, timed_out = _run_solver(code, str(ex["input_value"]), examples)
        if timed_out or got is None:
            ex_err += 1
        elif not is_correct(got, ex["output_value"]):
            ex_fail += 1

    got_q, timed_out = _run_solver(code, question, examples)
    q_pass = not timed_out and got_q is not None and is_correct(got_q, answer)
    verified = q_pass and ex_fail == 0 and ex_err == 0
    return verified, {"q_pass": q_pass, "ex_fail": ex_fail, "ex_err": ex_err, "cheat": False}


def _job(args: tuple) -> tuple[str, bool, dict]:
    rec, prob = args
    ok, stats = validate_record(rec, prob)
    return rec["id"], ok, stats


def main() -> None:
    records = [json.loads(line) for line in OUT.open() if line.strip()]
    prob_by_id: dict[str, dict] = {}
    for rec in records:
        p = PROB_DIR / f"{rec['id']}.jsonl"
        if p.exists():
            prob_by_id[rec["id"]] = json.loads(p.read_text())

    targets = [
        rec
        for rec in records
        if rec.get("category") == "cryptarithm_deduce"
        and rec.get("method") == "csp_template"
    ]
    print(f"Upgrading {len(targets)} csp_template solvers to generic cryptarithm wrapper", flush=True)

    for rec in targets:
        rec["python_solver"] = GENERIC_WRAPPER
        rec["method"] = "csp_generic"

    jobs = [(rec, prob_by_id[rec["id"]]) for rec in targets if rec["id"] in prob_by_id]
    n_verified = 0
    n_q_pass = 0
    t0 = time.monotonic()

    workers = max(1, min(32, 48))
    with Pool(workers) as pool:
        for i, (pid, ok, stats) in enumerate(
            pool.imap_unordered(_job, jobs, chunksize=4), 1
        ):
            for rec in records:
                if rec["id"] == pid:
                    rec["verified"] = ok
                    break
            if ok:
                n_verified += 1
            if stats.get("q_pass"):
                n_q_pass += 1
            if i % 100 == 0:
                print(
                    f"  [{i}/{len(jobs)}] verified={n_verified} q_pass={n_q_pass} "
                    f"elapsed={time.monotonic()-t0:.0f}s",
                    flush=True,
                )

    with OUT.open("w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    print(f"\nDone in {time.monotonic()-t0:.0f}s", flush=True)
    print(f"Verified: {n_verified}/{len(jobs)}", flush=True)
    print(f"Question pass (may fail example re-run): {n_q_pass}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    main()
