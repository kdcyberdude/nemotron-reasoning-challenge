"""Cluster bit_manipulation failures by solver-recovery profile.

For each failure, the solver attempts to recover a DAG that satisfies all
demos. Failures are then bucketed by:
- "unrecovered" (no DAG found within depth/time budget) — likely deep or
  requires operators outside our library.
- f"depth_{d}_{op_profile}" — solver succeeded at depth d with op-profile
  given by sorted (op, count) tuples.

Output JSON shape:
{
  "by_problem": [{"id": ..., "recovered": bool, "depth": int|None,
                  "op_profile": [(op, count), ...]|None}, ...],
  "clusters": {key: [problem_ids]},
  "cluster_sizes": {key: int},
  "recovered": int,
  "total": int,
}
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Sequence, Tuple

import pandas as pd

from bit_manipulation_plan.bitman.prompt import parse_demos_and_query
from bit_manipulation_plan.bitman.solver import solve


def classify_one(
    demos: Sequence[Tuple[int, int]],
    max_depth: int = 6,
    time_budget_s: float = 60.0,
) -> dict:
    candidate = solve(demos, max_depth=max_depth, time_budget_s=time_budget_s)
    if candidate is None:
        return {"recovered": False, "depth": None, "op_profile": None}
    op_profile = sorted(Counter(n.op for n in candidate.nodes).items())
    return {
        "recovered": True,
        "depth": len(candidate.nodes),
        "op_profile": op_profile,
    }


def classify_failures(
    failures_csv: Path,
    out_json: Path,
    max_depth: int = 6,
    time_budget_s: float = 60.0,
    progress_every: int = 20,
) -> None:
    df = pd.read_csv(failures_csv)
    results = []
    for i, (_, row) in enumerate(df.iterrows()):
        try:
            demos, _ = parse_demos_and_query(row["prompt"])
        except ValueError:
            results.append({
                "id": row["id"],
                "recovered": False,
                "depth": None,
                "op_profile": None,
                "error": "prompt_parse_failed",
            })
            continue
        r = classify_one(demos, max_depth=max_depth, time_budget_s=time_budget_s)
        r["id"] = row["id"]
        results.append(r)
        if (i + 1) % progress_every == 0:
            n_rec = sum(1 for x in results if x.get("recovered"))
            print(f"  ... {i + 1}/{len(df)}  recovered={n_rec}", flush=True)

    clusters: dict[str, list[str]] = {}
    for r in results:
        if not r.get("recovered"):
            key = "unrecovered"
        else:
            # Stringify the op_profile for JSON-safety
            op_profile_str = str(r["op_profile"])
            key = f"depth_{r['depth']}|{op_profile_str}"
        clusters.setdefault(key, []).append(r["id"])

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({
        "by_problem": results,
        "clusters": clusters,
        "cluster_sizes": {k: len(v) for k, v in clusters.items()},
        "recovered": sum(1 for r in results if r.get("recovered")),
        "total": len(results),
    }, indent=2))
    print(f"\nWrote {out_json}")
    print(f"  recovered: {sum(1 for r in results if r.get('recovered'))} / {len(results)}")
    print(f"  clusters: {len(clusters)}")
    top5 = sorted(clusters.items(), key=lambda kv: -len(kv[1]))[:5]
    for k, ids in top5:
        print(f"    {len(ids):>4}  {k[:120]}")


if __name__ == "__main__":
    import argparse
    import sys

    REPO = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(REPO))

    p = argparse.ArgumentParser()
    p.add_argument("--failures", default="bit_manipulation_plan/eval/failures_eval.csv")
    p.add_argument("--out", default="bit_manipulation_plan/data/failure_clusters.json")
    p.add_argument("--max-depth", type=int, default=6)
    p.add_argument("--time-budget-s", type=float, default=60.0)
    args = p.parse_args()
    classify_failures(
        failures_csv=Path(args.failures),
        out_json=Path(args.out),
        max_depth=args.max_depth,
        time_budget_s=args.time_budget_s,
    )
