"""Convert train_classified.parquet to JSONL format for teacher.py inference.

Usage:
    uv run python -m equation_numeric_guess_plan.eqnum.prep_teacher_input \
        --parquet equation_numeric_guess_plan/data/train_classified.parquet \
        --out     equation_numeric_guess_plan/data/train_for_teacher.jsonl
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--subtype", default=None,
                    help="Filter to 'deduce' or 'guess' only (default: all).")
    args = ap.parse_args()

    import pandas as pd
    df = pd.read_parquet(args.parquet)
    if args.subtype:
        df = df[df["subtype"] == args.subtype]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out_path.open("w") as f:
        for _, row in df.iterrows():
            f.write(json.dumps({
                "id":      str(row["id"]),
                "prompt":  str(row["prompt"]),
                "answer":  str(row["answer"]),
                "subtype": str(row.get("subtype", "")),
            }) + "\n")
            n += 1
    print(f"Wrote {n} puzzles to {args.out}")
    subtypes = df["subtype"].value_counts().to_dict() if "subtype" in df.columns else {}
    print(f"Subtype breakdown: {subtypes}")


if __name__ == "__main__":
    main()
