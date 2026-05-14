"""Build distillation problem JSONL from REAL train.csv cipher problems.

Source: dataset/train.csv  (filtered to category=cipher, minus held_out_real)
Output: cipher_plan/axes/07_distill_teacher/real_problems.jsonl

Each line: {"id": "<8hex>", "prompt": "...", "answer": "..."}

Selection:
  - All cipher problems whose id-hash makes them NOT held out
  - Deterministic: sort by id, take first N
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
csv.field_size_limit(sys.maxsize)

from cipher_plan.eval.split import is_held_out  # noqa: E402


def load_cipher_ids() -> set[str]:
    p = REPO / "dataset" / "train_categories.csv"
    with p.open() as f:
        r = csv.DictReader(f)
        return {row["id"] for row in r if row["category"] == "cipher"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100, help="Number of problems to extract")
    ap.add_argument("--output", type=Path,
                    default=REPO / "cipher_plan" / "axes" / "07_distill_teacher" / "real_problems.jsonl")
    args = ap.parse_args()

    cipher_ids = load_cipher_ids()
    train_eligible = {i for i in cipher_ids if not is_held_out(i)}

    in_path = REPO / "dataset" / "train.csv"
    rows = []
    with in_path.open() as f:
        r = csv.DictReader(f)
        for row in r:
            if row["id"] in train_eligible:
                rows.append({"id": row["id"], "prompt": row["prompt"], "answer": row["answer"]})

    # Deterministic sort + take first N
    rows.sort(key=lambda r: r["id"])
    selected = rows[: args.n]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        for r in selected:
            f.write(json.dumps(r) + "\n")

    print(f"Eligible (train.csv cipher minus held_out): {len(rows)}")
    print(f"Selected (first {args.n} by sorted id): {len(selected)}")
    print(f"Wrote: {args.output}")
    # Spot-check
    print(f"\nFirst problem id: {selected[0]['id']}")
    print(f"First answer: {selected[0]['answer']}")


if __name__ == "__main__":
    main()
