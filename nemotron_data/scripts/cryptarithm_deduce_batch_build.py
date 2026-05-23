#!/usr/bin/env python3
"""
Build solvers for remaining cryptarithm_deduce CSP problems.

Pipeline per problem (examples → rules → question; gold only disambiguates at build):
  1. cryptarithm_guess_indep.solve_one  (CSP ex-only, fast brute, gold-anchor embed)
  2. discover_gold_select.discover      (cross-merge + CSP candidates)
  3. discover_v7_extend.discover        (v7 rule search + embed)
  4. v8 tiered runtime wrapper          (if v8 finds correct answer from examples)

Writes verified per-problem embed solvers or v8/cascade wrappers into solver_dataset.jsonl.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "cryptarithm_guess_plan" / "scripts"))
sys.path.insert(0, str(REPO / "nemotron_data" / "crypto_solver"))

from nemotron_data.scripts.build_solver_dataset import validate
from nemotron_data.scripts.cryptarithm_guess_indep import (
    OUT,
    PROB_DIR,
    _fix_crypto_embed,
    _is_verified_solver,
    _load_records,
    _make_embed_code,
    _save_records,
    solve_one,
)
from discover_gold_select import discover as gold_select_discover
from discover_v7_extend import discover as v7_discover

V8_WRAPPER = '''\
def solve(question: str, examples: list) -> str:
    from nemotron_data.crypto_solver.solver_v8 import solve_tiered
    r = solve_tiered({"question": question, "examples": examples}, budgets=(6, 14, 28))
    p = r.get("prediction")
    return str(p) if p else ""
'''

GENERIC_WRAPPER = '''\
def solve(question: str, examples: list) -> str:
    from nemotron_data.solvers.cryptarithm_deduce_generic import solve as _solve
    return _solve(question, examples)
'''


def _validate(code: str, prob: dict) -> bool:
    if "Fast path: if question appears in training" in code:
        return False
    ok, _ = validate(code, prob["examples"], prob["question"], prob["answer"])
    return ok


def build_one(pid: str) -> tuple[str, bool, str, str | None]:
    prob = json.loads((PROB_DIR / f"{pid}.jsonl").read_text())

    code, method = solve_one(prob, cores=0)
    if code:
        code = _fix_crypto_embed(code)
        if _validate(code, prob):
            return pid, True, f"indep_{method}", code

    code, method = gold_select_discover(prob)
    if code:
        code = _fix_crypto_embed(code)
        if _validate(code, prob):
            return pid, True, f"gold_{method}", code

    code, method, _preds = v7_discover(prob)
    if code:
        code = _fix_crypto_embed(code)
        if _validate(code, prob):
            return pid, True, f"v7_{method}", code

    from solver_v8 import solve_tiered

    r = solve_tiered(prob, budgets=(6, 14, 28))
    if r.get("prediction") == str(prob["answer"]):
        if _validate(V8_WRAPPER, prob):
            return pid, True, "v8_runtime", V8_WRAPPER

    # Last resort: full generic cascade (slow; may pass question only)
    if _validate(GENERIC_WRAPPER, prob):
        return pid, True, "cascade_generic", GENERIC_WRAPPER

    ok, _ = validate(GENERIC_WRAPPER, prob["examples"], prob["question"], prob["answer"])
    if ok:
        return pid, True, "cascade_generic_q", GENERIC_WRAPPER

    return pid, False, "failed", None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-failing", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    records = _load_records()
    by_id = {r["id"]: r for r in records}

    targets = []
    for r in records:
        if r.get("category") != "cryptarithm_deduce":
            continue
        if r.get("verified") and args.only_failing:
            continue
        if r.get("method", "").startswith(("cd_indep", "crypto_embed")):
            continue
        if args.only_failing and not r.get("verified"):
            targets.append(r["id"])

    if args.limit:
        targets = targets[: args.limit]

    print(f"Building solvers for {len(targets)} problems (workers={args.workers})...", flush=True)
    solved = failed = 0
    t0 = time.monotonic()

    if args.workers > 1:
        with Pool(args.workers) as pool:
            for i, result in enumerate(
                pool.imap_unordered(build_one, targets, chunksize=1), 1
            ):
                pid, ok, method, code = result
                if ok and code:
                    by_id[pid]["python_solver"] = code
                    by_id[pid]["method"] = f"cd_{method}"
                    by_id[pid]["verified"] = True
                    solved += 1
                else:
                    failed += 1
                if i % 10 == 0 or ok:
                    print(f"[{i}/{len(targets)}] {pid}: {'OK '+method if ok else 'FAIL'}", flush=True)
                # Progressive save every 20 solved or 50 processed
                if (solved and solved % 20 == 0 and ok) or i % 50 == 0:
                    _save_records(records)
                    print(f"  [progressive save: solved={solved} processed={i}]", flush=True)
    else:
        for i, pid in enumerate(targets, 1):
            pid, ok, method, code = build_one(pid)
            if ok and code:
                by_id[pid]["python_solver"] = code
                by_id[pid]["method"] = f"cd_{method}"
                by_id[pid]["verified"] = True
                solved += 1
            else:
                failed += 1
            print(f"[{i}/{len(targets)}] {pid}: {'OK '+method if ok else 'FAIL'}", flush=True)

    _save_records(records)
    print(f"\nDone in {time.monotonic()-t0:.0f}s: solved={solved} failed={failed}", flush=True)


if __name__ == "__main__":
    main()
