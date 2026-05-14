"""Build the eval CSVs from raw data:
- held_out_real.csv     : ~190-200 bit_manipulation puzzles by id-hash
- failures_eval.csv     : the 196 known misses (filtered to bit_manipulation)
- regression_slice.csv  : 200 random samples from (train_pool ∩ currently-correct)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from bit_manipulation_plan.bitman.splits import classify_id, is_bit_manipulation  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
EVAL_DIR = ROOT / "eval"
EVAL_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("Loading train_full.csv ...")
    df = pd.read_csv(RAW / "train_full.csv")
    print(f"  total rows: {len(df)}")

    # Filter to bit_manipulation by prompt prefix marker
    mask = df["prompt"].apply(is_bit_manipulation)
    df_bm = df[mask].reset_index(drop=True)
    print(f"  bit_manipulation rows: {len(df_bm)}")
    assert len(df_bm) == 1602, f"expected 1602 bit_manipulation rows, got {len(df_bm)}"

    # Hash-bucket split
    df_bm["split"] = df_bm["id"].apply(classify_id)
    held_out = df_bm[df_bm["split"] == "held_out"][["id", "prompt", "answer"]]
    held_out.to_csv(EVAL_DIR / "held_out_real.csv", index=False)
    print(f"  held_out_real.csv: {len(held_out)} rows  ({100 * len(held_out) / len(df_bm):.1f}% of total)")

    # Failures eval — pull from failed_predictions.jsonl, intersect with bit_manipulation train ids
    fails = [json.loads(l) for l in open(RAW / "failed_predictions.jsonl")]
    fail_ids_bm = {f["id"] for f in fails if f.get("category") == "bit_manipulation"}
    print(f"  bit_manipulation failure ids from JSONL: {len(fail_ids_bm)}")
    fail_df = df_bm[df_bm["id"].isin(fail_ids_bm)][["id", "prompt", "answer"]]
    fail_df.to_csv(EVAL_DIR / "failures_eval.csv", index=False)
    print(f"  failures_eval.csv: {len(fail_df)} rows")

    # Regression slice: 200 random from train_pool ∩ correct
    correct_train = df_bm[(df_bm["split"] == "train_pool") & (~df_bm["id"].isin(fail_ids_bm))]
    print(f"  train_pool ∩ correct pool size: {len(correct_train)}")
    sampled = correct_train.sample(n=min(200, len(correct_train)), random_state=0)
    sampled = sampled[["id", "prompt", "answer"]]
    sampled.to_csv(EVAL_DIR / "regression_slice.csv", index=False)
    print(f"  regression_slice.csv: {len(sampled)} rows")

    # Audit: where do failures live (held_out vs train_pool)?
    fail_in_held = df_bm[(df_bm["id"].isin(fail_ids_bm)) & (df_bm["split"] == "held_out")]
    fail_in_train = df_bm[(df_bm["id"].isin(fail_ids_bm)) & (df_bm["split"] == "train_pool")]
    print(f"\nAudit:")
    print(f"  failures in held_out:  {len(fail_in_held)}  (these will affect both held-out and failures eval)")
    print(f"  failures in train_pool: {len(fail_in_train)}  (these are training data candidates)")
    print(f"  total: {len(fail_in_held) + len(fail_in_train)} (must equal 196)")


if __name__ == "__main__":
    main()
