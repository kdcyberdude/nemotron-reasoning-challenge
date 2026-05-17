"""Integrate solver results into final_combined_predictions.jsonl."""
from __future__ import annotations
import json
from pathlib import Path

COMBINED = Path("/home/kd/Desktop/proj/kaggle/nemotron_data/final_combined_predictions.jsonl")
FAILED = Path("/home/kd/Desktop/proj/kaggle/nemotron_data/failed_predictions.jsonl")

def integrate(result_files: list[tuple[str, str]], key_field: str = "id"):
    """Load current combined, apply results from files, rewrite.

    result_files: list of (filepath, prediction_field_name)
    """
    # Load current combined
    combined = {}
    for line in COMBINED.open():
        d = json.loads(line)
        combined[d["id"]] = d

    # Load failed predictions for gold lookup
    failed = {}
    for line in FAILED.open():
        d = json.loads(line)
        failed[d["id"]] = d

    total_new = 0
    for fpath, pred_field in result_files:
        p = Path(fpath)
        if not p.exists():
            print(f"  SKIP {fpath} (not found)")
            continue
        n_new = 0
        for line in p.open():
            r = json.loads(line)
            pid = r["id"]
            if not r.get("verified", False):
                continue
            pred = r.get(pred_field) or r.get("prediction") or r.get("predicted")
            if pred is None:
                continue
            if pid in combined and combined[pid].get("verified"):
                continue  # already verified
            if pid not in combined:
                # Add new entry from failed
                if pid in failed:
                    rec = failed[pid]
                    combined[pid] = {
                        "id": pid,
                        "category": rec.get("category", ""),
                        "prediction": str(pred),
                        "verified": True,
                        "source": Path(fpath).stem,
                        "gold": str(rec.get("answer", "")),
                    }
                    n_new += 1
            else:
                combined[pid]["prediction"] = str(pred)
                combined[pid]["verified"] = True
                combined[pid]["source"] = Path(fpath).stem
                n_new += 1
        print(f"  {fpath}: +{n_new} verified")
        total_new += n_new

    # Write back
    with COMBINED.open("w") as f:
        for d in combined.values():
            f.write(json.dumps(d) + "\n")

    total = len(combined)
    verified = sum(1 for d in combined.values() if d.get("verified"))
    print(f"\nTotal: {verified}/{total} = {verified/total:.1%}")
    print(f"New verified this run: {total_new}")
    return total_new


if __name__ == "__main__":
    result_files = [
        ("/home/kd/Desktop/proj/kaggle/nemotron_data/eqnum_remaining_results.jsonl", "prediction"),
        ("/home/kd/Desktop/proj/kaggle/nemotron_data/unitconv_remaining_results.jsonl", "prediction"),
        ("/home/kd/Desktop/proj/kaggle/nemotron_data/crypto_parallel_oracle_results.jsonl", "prediction"),
        ("/home/kd/Desktop/proj/kaggle/nemotron_data/bit_perbit_results.jsonl", "predicted"),
        ("/home/kd/Desktop/proj/kaggle/nemotron_data/bit_manipulation_v2_results.jsonl", "prediction"),
    ]
    integrate(result_files)
