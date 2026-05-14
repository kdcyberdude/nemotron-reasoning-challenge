"""Compute solver-recovery coverage on held-out across depths 1..K.

For each held-out puzzle, run the solver with progressively larger depth
budgets and record the smallest depth at which it succeeds. Output:

{
  "by_problem": [{"id": ..., "depth": int|None}, ...],
  "cumulative_coverage_by_depth": {1: 0.04, 2: 0.21, ..., 6: 0.83},
  "total": int,
}

This is axis 7.3 — sets the theoretical upper bound for any recipe that
relies on the solver as a training-time oracle.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from bit_manipulation_plan.bitman.prompt import parse_demos_and_query  # noqa: E402
from bit_manipulation_plan.bitman.solver import solve  # noqa: E402


def main(
    eval_csv: Path,
    out_json: Path,
    max_depth: int = 6,
    per_depth_budget_s: float = 30.0,
    progress_every: int = 10,
) -> None:
    df = pd.read_csv(eval_csv)
    results = []
    for i, (_, row) in enumerate(df.iterrows()):
        try:
            demos, _ = parse_demos_and_query(row["prompt"])
        except ValueError:
            results.append({"id": row["id"], "depth": None, "error": "prompt_parse_failed"})
            continue
        rec_depth = None
        for d in range(1, max_depth + 1):
            cand = solve(demos, max_depth=d, time_budget_s=per_depth_budget_s)
            if cand is not None:
                rec_depth = d
                break
        results.append({"id": row["id"], "depth": rec_depth})
        if (i + 1) % progress_every == 0:
            n_rec = sum(1 for r in results if r["depth"] is not None)
            print(f"  ... {i + 1}/{len(df)}  recovered={n_rec}", flush=True)

    coverage = {}
    for d in range(1, max_depth + 1):
        n_hit = sum(1 for r in results if r["depth"] is not None and r["depth"] <= d)
        coverage[d] = n_hit / len(results) if results else 0.0

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({
        "by_problem": results,
        "cumulative_coverage_by_depth": coverage,
        "total": len(results),
        "eval_csv": str(eval_csv),
    }, indent=2))
    print(f"\nWrote {out_json}")
    print(f"Solver ceiling on {eval_csv.name} (depth -> cumulative recovery):")
    for d, c in coverage.items():
        print(f"  depth {d}: {c:.1%}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--eval-csv", default="bit_manipulation_plan/eval/held_out_real.csv")
    p.add_argument("--out", default="bit_manipulation_plan/data/solver_ceiling.json")
    p.add_argument("--max-depth", type=int, default=6)
    p.add_argument("--per-depth-budget-s", type=float, default=30.0)
    args = p.parse_args()
    main(
        eval_csv=Path(args.eval_csv),
        out_json=Path(args.out),
        max_depth=args.max_depth,
        per_depth_budget_s=args.per_depth_budget_s,
    )
