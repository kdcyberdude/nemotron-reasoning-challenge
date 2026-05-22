#!/usr/bin/env python3
"""Merge per-problem solver .py files into dataset/solver_dataset.jsonl."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from nemotron_data.scripts.build_solver_dataset import validate  # noqa: E402
from nemotron_data.scripts.fix_solvers import _fix_crypto_embed  # noqa: E402

OUT = REPO / "dataset" / "solver_dataset.jsonl"
PROB_DIR = REPO / "dataset" / "problems"
SOLVER_DIR = REPO / "cryptarithm_guess_plan" / "data" / "indep_solvers"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solver-dir", type=Path, default=SOLVER_DIR)
    args = ap.parse_args()

    records = [json.loads(l) for l in OUT.read_text().splitlines() if l.strip()]
    by_id = {r["id"]: r for r in records}

    updated = failed = 0
    for path in sorted(args.solver_dir.glob("*.py")):
        pid = path.stem
        if pid not in by_id:
            print(f"skip unknown id {pid}")
            continue
        code = path.read_text()
        if "def solve(" not in code:
            print(f"skip {pid}: no solve()")
            continue
        prob = json.loads((PROB_DIR / f"{pid}.jsonl").read_text())
        code = _fix_crypto_embed(code)
        ok, msg = validate(code, prob["examples"], prob["question"], prob["answer"])
        if not ok:
            print(f"FAIL validate {pid}: {msg}")
            failed += 1
            continue
        by_id[pid]["python_solver"] = code
        by_id[pid]["method"] = "cg_indep_manual"
        by_id[pid]["verified"] = True
        updated += 1
        print(f"OK {pid}")

    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n")
    print(f"updated={updated} failed={failed}")


if __name__ == "__main__":
    main()
