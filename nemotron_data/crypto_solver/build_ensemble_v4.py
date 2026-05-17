"""
ensemble_v4.py — Extends ensemble_v3 with v12 AST solver predictions.

Strategy:
- Start with ensemble_v3 as base
- For pred=None entries in ensemble_v3, check v12 predictions (solver_v12_stuck_predictions.jsonl)
- v12 predictions take priority (they come from a consistent digit mapping)
- If v12 also None, check v13/v14b (both got 0 fits on stuck problems, so likely all None)
- If still None, keep ensemble_v3 result (could be a vote_fill wrong prediction - keep it)
"""
import json
from pathlib import Path
from collections import Counter

HERE = Path(__file__).parent
DATA_DIR = HERE.parent

ENS_V3 = HERE / "ensemble_v3.jsonl"
V12_PREDS = HERE / "solver_v12_stuck_predictions.jsonl"
V13_PREDS = HERE / "solver_v13_stuck.jsonl"  # pred=None for all; for vote collection
V14B_PREDS = HERE / "solver_v14b_stuck.jsonl"  # no predictions
FAILED_PREDS = DATA_DIR / "failed_predictions.jsonl"
OUT = HERE / "ensemble_v4.jsonl"


def load_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f]


def main():
    ens_v3 = {r["id"]: r for r in load_jsonl(ENS_V3)}
    failed_ids = {json.loads(l)["id"] for l in open(FAILED_PREDS)}
    
    # Load v12 predictions
    v12_preds = {}
    if V12_PREDS.exists():
        for r in load_jsonl(V12_PREDS):
            v12_preds[r["id"]] = r.get("prediction")
        print(f"Loaded v12 predictions: {len(v12_preds)} entries, "
              f"{sum(1 for p in v12_preds.values() if p is not None)} non-None")
    else:
        print("WARNING: v12 predictions not found")
    
    # Load v13 predictions (all None, but load anyway)
    v13_preds = {}
    if V13_PREDS.exists():
        for r in load_jsonl(V13_PREDS):
            v13_preds[r["id"]] = r.get("prediction")
        print(f"Loaded v13 predictions: {len(v13_preds)} entries, "
              f"{sum(1 for p in v13_preds.values() if p is not None)} non-None")
    
    results = []
    stats = Counter()
    
    for pid, rec in ens_v3.items():
        old_pred = rec.get("prediction")
        gold = rec.get("gold")
        
        if old_pred is not None:
            # Already has a prediction - keep it (layer 1)
            results.append({**rec, "strategy_v4": "v3_kept"})
            stats["v3_kept"] += 1
        else:
            # Try v12 prediction
            v12_pred = v12_preds.get(pid)
            if v12_pred is not None:
                verified = v12_pred == gold
                results.append({
                    **rec,
                    "prediction": v12_pred,
                    "verified": verified,
                    "strategy": "v12_ast",
                    "strategy_v4": "v12_ast",
                })
                stats["v12_ast"] += 1
            else:
                # Try v13 prediction
                v13_pred = v13_preds.get(pid)
                if v13_pred is not None:
                    verified = v13_pred == gold
                    results.append({
                        **rec,
                        "prediction": v13_pred,
                        "verified": verified,
                        "strategy": "v13",
                        "strategy_v4": "v13",
                    })
                    stats["v13"] += 1
                else:
                    results.append({**rec, "strategy_v4": "still_none"})
                    stats["still_none"] += 1
    
    # Write output
    with open(OUT, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    
    total = len(results)
    verified = sum(1 for r in results if r.get("verified"))
    failed_rows = [r for r in results if r["id"] in failed_ids]
    failed_verified = sum(1 for r in failed_rows if r.get("verified"))
    failed_none = sum(1 for r in failed_rows if r.get("prediction") is None)
    
    print(f"\n{'='*60}")
    print(f"Total records: {total}")
    print(f"  v3_kept: {stats['v3_kept']}")
    print(f"  v12_ast fill: {stats['v12_ast']}")
    print(f"  v13 fill: {stats['v13']}")
    print(f"  still_none: {stats['still_none']}")
    print(f"\nVerified (all): {verified}/{total}")
    print(f"\nFailed subset: {len(failed_rows)}")
    print(f"  Verified: {failed_verified}/758")
    print(f"  Still None: {failed_none}")
    print(f"\nImprovement over ensemble_v3: +{failed_verified - 184}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
