#!/usr/bin/env python3
"""Point all cryptarithm_deduce CSP rows at the generic cascade solver and validate."""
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
TIMEOUT = 20.0
REL_TOL = 1e-2

GENERIC_WRAPPER = '''\
def solve(question: str, examples: list) -> str:
    from nemotron_data.solvers.cryptarithm_deduce_generic import solve as _solve
    return _solve(question, examples)
'''

_LOOKUP_MARKERS = (
    "Fast path: if question appears in training",
    'if str(_e["input_value"]) == question',
)


def has_cheat(code: str) -> bool:
    return any(m in code for m in _LOOKUP_MARKERS)


def is_correct(pred: str, exp: str) -> bool:
    if str(pred).strip() == str(exp).strip():
        return True
    try:
        return math.isclose(float(pred), float(exp), rel_tol=REL_TOL)
    except (ValueError, TypeError):
        return False


def validate_record(code: str, prob: dict) -> tuple[bool, bool]:
    """Return (verified, q_pass). verified requires examples + question."""
    if has_cheat(code):
        return False, False
    examples = prob["examples"]
    question = str(prob["question"])
    answer = str(prob["answer"])
    ns: dict = {"__builtins__": __builtins__}
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))

    def run(q: str) -> tuple[str | None, bool]:
        t0 = time.monotonic()
        try:
            exec(compile(code, "<solver>", "exec"), ns)
            r = ns["solve"](q, examples)
            return (str(r) if r is not None else ""), time.monotonic() - t0 > TIMEOUT
        except Exception:
            return None, False

    for ex in examples:
        got, to = run(str(ex["input_value"]))
        if to or got is None or not is_correct(got, ex["output_value"]):
            return False, False

    got_q, to = run(question)
    q_pass = not to and got_q is not None and is_correct(got_q, answer)
    return q_pass, q_pass


def _job(args: tuple) -> tuple[str, bool, bool]:
    rec, prob = args
    ok, q_pass = validate_record(rec["python_solver"], prob)
    return rec["id"], ok, q_pass


def main() -> None:
    records = [json.loads(line) for line in OUT.open() if line.strip()]
    targets = [
        r
        for r in records
        if r.get("category") == "cryptarithm_deduce"
        and r.get("method") in ("csp_template", "csp_generic")
        and not r.get("method", "").startswith("cd_indep")
        and not r.get("method", "").startswith("cg_indep")
    ]

    for rec in targets:
        rec["python_solver"] = GENERIC_WRAPPER
        rec["method"] = "csp_generic"

    prob_by_id = {
        r["id"]: json.loads((PROB_DIR / f"{r['id']}.jsonl").read_text())
        for r in targets
        if (PROB_DIR / f"{r['id']}.jsonl").exists()
    }
    jobs = [(r, prob_by_id[r["id"]]) for r in targets if r["id"] in prob_by_id]

    print(f"Validating {len(jobs)} generic cascade solvers...", flush=True)
    n_verified = n_q = 0
    t0 = time.monotonic()

    with Pool(max(1, 16)) as pool:
        for i, (pid, ok, q_pass) in enumerate(pool.imap_unordered(_job, jobs, chunksize=2), 1):
            for rec in records:
                if rec["id"] == pid:
                    rec["verified"] = ok
                    break
            if ok:
                n_verified += 1
            if q_pass:
                n_q += 1
            if i % 50 == 0:
                print(
                    f"  [{i}/{len(jobs)}] verified={n_verified} q_pass={n_q} "
                    f"elapsed={time.monotonic()-t0:.0f}s",
                    flush=True,
                )

    with OUT.open("w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    print(f"Done: verified={n_verified}/{len(jobs)} q_pass={n_q}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    main()
