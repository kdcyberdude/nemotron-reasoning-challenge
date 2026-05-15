"""Run solver_v2 on all 164 puzzles, time-budgeted."""
import sys
import json
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cryptag.solver_v2 import solve  # noqa: E402


def main():
    splits = json.load(open("cryptarithm_guess_plan/data/splits/guess_splits.json"))
    ids = splits["guess_train"] + splits["guess_val"] + splits["guess_test"]
    df = pd.read_csv("dataset/train.csv").set_index("id")

    budget = float(sys.argv[1]) if len(sys.argv) > 1 else 15.0

    t0 = time.time()
    correct = 0
    results = []
    for i, pid in enumerate(ids):
        prompt = df.loc[pid, "prompt"]
        gold = df.loc[pid, "answer"]
        t_start = time.time()
        r = solve(prompt, time_budget_s=budget)
        el = time.time() - t_start
        is_correct = r.answer == gold
        if is_correct: correct += 1
        results.append({
            "id": pid, "gold": gold, "pred": r.answer, "correct": is_correct,
            "outcome": r.outcome.value, "elapsed_s": el,
        })
        print(f"[{i+1:3}/{len(ids)}] {pid} pred={r.answer!r:>14} gold={gold!r:>14} {'OK' if is_correct else '  '} {el:.1f}s", flush=True)

    print(f"\nFinal: correct={correct}/{len(ids)} = {100*correct/len(ids):.1f}%")
    print(f"Total: {time.time()-t0:.0f}s")

    out_path = "cryptarithm_guess_plan/data/solver_v2_eval.json"
    with open(out_path, "w") as f:
        json.dump({"correct": correct, "total": len(ids), "results": results}, f, indent=2)
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
