# cipher_plan/scripts/build_held_out_real.py
"""Materialize the held-out cipher eval set as CSV.

Output columns: id, prompt, answer.
Selected by deterministic id-hash split (eval/split.py).
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
csv.field_size_limit(sys.maxsize)

# Imports work when running with `uv run python cipher_plan/scripts/build_held_out_real.py`
sys.path.insert(0, str(REPO))
from cipher_plan.eval.split import is_held_out  # noqa: E402


def load_cipher_ids() -> set[str]:
    p = REPO / "dataset" / "train_categories.csv"
    with p.open() as f:
        r = csv.DictReader(f)
        return {row["id"] for row in r if row["category"] == "cipher"}


def main() -> None:
    cipher_ids = load_cipher_ids()
    held_out_ids = {i for i in cipher_ids if is_held_out(i)}
    in_path = REPO / "dataset" / "train.csv"
    out_path = REPO / "cipher_plan" / "eval" / "held_out_real.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_written = 0
    with in_path.open() as fin, out_path.open("w", newline="") as fout:
        r = csv.DictReader(fin)
        w = csv.DictWriter(fout, fieldnames=["id", "prompt", "answer"])
        w.writeheader()
        for row in r:
            if row["id"] in held_out_ids:
                w.writerow({"id": row["id"], "prompt": row["prompt"], "answer": row["answer"]})
                n_written += 1
    print(f"Wrote {n_written} held-out cipher problems to {out_path}")


if __name__ == "__main__":
    main()
