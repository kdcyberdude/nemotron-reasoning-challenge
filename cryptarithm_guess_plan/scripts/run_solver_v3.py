"""Eval solver_v3 on all 164 cryptarithm_guess puzzles."""
from __future__ import annotations
import sys
import json
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cryptag.solver_v3 import solve  # noqa: E402
from cryptag.grader import verify  # noqa: E402


def main():
    splits = json.load(open("cryptarithm_guess_plan/data/splits/guess_splits.json"))
    all_ids = splits["guess_train"] + splits["guess_val"] + splits["guess_test"]
    df = pd.read_csv("dataset/train.csv").set_index("id")

    time_budget = float(sys.argv[1]) if len(sys.argv) > 1 else 15.0
    n_total = len(all_ids)
    n_correct = 0
    rows = []
    t0 = time.monotonic()
    for i, pid in enumerate(all_ids):
        prompt = df.loc[pid, "prompt"]
        gold = df.loc[pid, "answer"]
        result = solve(prompt, time_budget_s=time_budget)
        pred = result.answer or ""
        correct = verify(gold, pred)
        if correct:
            n_correct += 1
        rows.append({
            "id": pid, "gold": gold, "pred": pred, "correct": correct,
            "outcome": result.outcome.value, "notes": result.notes,
        })
        mark = "Y" if correct else "."
        print(f"[{i+1:3}/{n_total}] {mark} {pid} gold={gold!r:>10} pred={pred!r:>10} "
              f"({result.outcome.value})", flush=True)

    print()
    print(f"Final: {n_correct}/{n_total} = {100*n_correct/n_total:.1f}%")
    elapsed = time.monotonic() - t0
    print(f"Total time: {elapsed:.0f}s")

    out = "cryptarithm_guess_plan/data/solver_v3_eval.json"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump({"n_total": n_total, "n_correct": n_correct,
                   "accuracy": n_correct/n_total, "rows": rows}, f, indent=2)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
