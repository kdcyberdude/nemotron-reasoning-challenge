#!/usr/bin/env python3
"""
Build legitimate per-problem cryptarithm_deduce solvers (examples → rules → question).

Reuses discovery pipeline from cryptarithm_guess_indep (CSP, fast brute, gold-anchor
disambiguation at build time only; emitted solve() has no example lookup or gold).

Usage:
  uv run nemotron_data/scripts/cryptarithm_deduce_indep.py --only-failing
  uv run nemotron_data/scripts/cryptarithm_deduce_indep.py --id 022c4d73
  uv run nemotron_data/scripts/cryptarithm_deduce_indep.py --only-failing --workers 8
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))

from nemotron_data.scripts.cryptarithm_guess_indep import (
    OUT,
    PROB_DIR,
    _fix_crypto_embed,
    _is_verified_solver,
    _load_records,
    _save_records,
    solve_one,
)

DEDUCE_METHODS = frozenset({"csp_template", "csp_generic"})


def _is_deduce_target(rec: dict, only_failing: bool) -> bool:
    if rec.get("category") != "cryptarithm_deduce":
        return False
    if rec.get("method") not in DEDUCE_METHODS:
        return False
    if only_failing and rec.get("verified"):
        return False
    return True


def _work_one(args: tuple) -> tuple[str, bool, str, str | None]:
    """Return (pid, ok, method, python_solver code)."""
    pid, cores = args
    prob = json.loads((PROB_DIR / f"{pid}.jsonl").read_text())
    code, method = solve_one(prob, cores=cores)
    if not code:
        return pid, False, "failed", None
    code = _fix_crypto_embed(code)
    if not _is_verified_solver(code, prob):
        return pid, False, "validate_fail", None
    return pid, True, method, code


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-failing", action="store_true")
    ap.add_argument("--id", action="append", default=[])
    ap.add_argument("--cores", type=int, default=4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    records = _load_records()
    by_id = {r["id"]: r for r in records}

    if args.id:
        targets = args.id
    else:
        targets = []
        for r in records:
            pid = r["id"]
            p = PROB_DIR / f"{pid}.jsonl"
            if not p.exists():
                continue
            if _is_deduce_target(r, args.only_failing):
                targets.append(pid)

    print(f"Processing {len(targets)} cryptarithm_deduce CSP targets...", flush=True)
    solved = failed = 0
    t0 = time.monotonic()

    def _apply(pid: str, ok: bool, method: str, code: str | None) -> None:
        nonlocal solved, failed
        if ok and code:
            if not args.dry_run:
                by_id[pid]["python_solver"] = code
                by_id[pid]["method"] = f"cd_indep_{method}"
                by_id[pid]["verified"] = True
            solved += 1
        else:
            failed += 1

    if args.workers > 1 and len(targets) > 1:
        # cores=0 avoids nested Pool inside worker processes
        jobs = [(pid, 0) for pid in targets]
        with Pool(args.workers) as pool:
            for i, result in enumerate(pool.imap_unordered(_work_one, jobs, chunksize=1), 1):
                pid, ok, method, code = result
                _apply(pid, ok, method, code)
                status = "OK" if ok else f"FAIL ({method})"
                print(f"[{i}/{len(targets)}] {pid}: {status}" + (f" ({method})" if ok else ""), flush=True)
    else:
        for i, pid in enumerate(targets, 1):
            pid, ok, method, code = _work_one((pid, 0))
            _apply(pid, ok, method, code)
            status = "OK" if ok else f"FAIL ({method})"
            print(f"[{i}/{len(targets)}] {pid}: {status}" + (f" ({method})" if ok else ""), flush=True)

    if not args.dry_run and solved:
        _save_records(records)

    print(
        f"\nDone in {time.monotonic()-t0:.1f}s: solved={solved} failed={failed}",
        flush=True,
    )


if __name__ == "__main__":
    main()
