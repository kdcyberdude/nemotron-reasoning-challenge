#!/usr/bin/env python3
"""Replace cryptarithm_deduce csp_template solvers with clean example-derived CSP.

Removes the example-lookup reward hack (solve() returning training output when
question matches an example input).  Re-validates previously verified entries first.
"""
from __future__ import annotations

import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO / "nemotron_data" / "scripts"))

from build_solver_dataset import _make_crypto_direct_code  # noqa: E402

OUT = REPO / "dataset" / "solver_dataset.jsonl"
PROB_DIR = REPO / "dataset" / "problems"
TIMEOUT = 10.0
REL_TOL = 1e-2

CLEAN_CSP_CODE = _make_crypto_direct_code("")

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
    """Return (result, timed_out)."""
    ns: dict = {}
    t0 = time.monotonic()
    try:
        exec(compile(code, "<solver>", "exec"), ns)
        result = ns["solve"](question, examples)
        timed_out = time.monotonic() - t0 > TIMEOUT
        return (str(result) if result is not None else ""), timed_out
    except Exception:
        return None, False


def validate_csp_solver(code: str, prob: dict) -> tuple[bool, dict]:
    """True iff solver derives from examples (no cheat) and passes question."""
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
    q_pass = (
        not timed_out
        and got_q is not None
        and is_correct(got_q, answer)
    )

    # Question pass is required; examples must not error and should match when
    # the CSP re-derives rules from the full training set (no lookup shortcut).
    verified = q_pass and ex_fail == 0 and ex_err == 0
    return verified, {
        "cheat": False,
        "q_pass": q_pass,
        "ex_fail": ex_fail,
        "ex_err": ex_err,
    }


def _validate_job(args: tuple) -> tuple[str, bool, dict]:
    rec, prob = args
    ok, stats = validate_csp_solver(rec["python_solver"], prob)
    return rec["id"], ok, stats


def main() -> None:
    records = [json.loads(line) for line in OUT.open() if line.strip()]
    prob_by_id: dict[str, dict] = {}
    for rec in records:
        p = PROB_DIR / f"{rec['id']}.jsonl"
        if p.exists():
            prob_by_id[rec["id"]] = json.loads(p.read_text())

    n_patched = 0
    prev_verified_ids: list[str] = []
    for rec in records:
        if (
            rec.get("category") == "cryptarithm_deduce"
            and rec.get("method") == "csp_template"
        ):
            if rec.get("verified"):
                prev_verified_ids.append(rec["id"])
            rec["python_solver"] = CLEAN_CSP_CODE
            n_patched += 1

    print(f"Patched {n_patched} csp_template solvers (removed example lookup)", flush=True)
    print(f"Re-validating {len(prev_verified_ids)} previously verified...", flush=True)

    jobs = [
        (rec, prob_by_id[rec["id"]])
        for rec in records
        if rec["id"] in prev_verified_ids and rec["id"] in prob_by_id
    ]

    still_verified = 0
    q_only = 0
    with Pool(max(1, 8)) as pool:
        for pid, ok, stats in pool.imap_unordered(_validate_job, jobs, chunksize=2):
            for rec in records:
                if rec["id"] == pid:
                    rec["verified"] = ok
                    break
            if ok:
                still_verified += 1
            elif stats.get("q_pass"):
                q_only += 1

    print(
        f"Previously verified: {len(prev_verified_ids)} → still verified: {still_verified}",
        flush=True,
    )
    if q_only:
        print(f"  ({q_only} pass question but fail example re-inference/timeout)", flush=True)

    with OUT.open("w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    print(f"Wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
