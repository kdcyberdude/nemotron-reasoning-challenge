"""Build v2 deterministic-CoT corpus from real train.csv cipher problems.

Same as build_determ_corpus.py but uses cot_writer_v2 (shorter focused traces).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
csv.field_size_limit(sys.maxsize)

from cipher_plan.data.cot_writer_v2 import write_cot  # noqa: E402
from cipher_plan.data.derive_sigma import derive_sigma, parse_problem  # noqa: E402
from cipher_plan.eval.split import is_held_out  # noqa: E402


def load_cipher_ids() -> set[str]:
    p = REPO / "dataset" / "train_categories.csv"
    with p.open() as f:
        r = csv.DictReader(f)
        return {row["id"] for row in r if row["category"] == "cipher"}


def main() -> None:
    cipher_ids = load_cipher_ids()
    train_eligible = {i for i in cipher_ids if not is_held_out(i)}
    print(f"Cipher problems available: {len(train_eligible)}")

    in_path = REPO / "dataset" / "train.csv"
    out_path = REPO / "cipher_plan" / "data" / "corpora" / "determ_train_cot_v2.jsonl"

    n_written = 0
    n_skipped = 0
    with in_path.open() as fin, out_path.open("w") as fout:
        r = csv.DictReader(fin)
        for row in r:
            if row["id"] not in train_eligible:
                continue
            try:
                problem = parse_problem(row["prompt"], row["answer"])
                sigma, consistent, _ = derive_sigma(problem)
            except (AssertionError, ValueError):
                n_skipped += 1
                continue
            if not consistent or not {c for c in problem.query if c.isalpha()}.issubset(sigma.keys()):
                n_skipped += 1
                continue
            cot = write_cot(problem, sigma, answer=row["answer"].strip())
            fout.write(json.dumps({
                "id": row["id"],
                "prompt": row["prompt"],
                "teacher_cot": cot,
                "answer": row["answer"].strip(),
                "correct": True,
            }) + "\n")
            n_written += 1
    print(f"Wrote {n_written} v2 traces, skipped {n_skipped}, out: {out_path}")


if __name__ == "__main__":
    main()
