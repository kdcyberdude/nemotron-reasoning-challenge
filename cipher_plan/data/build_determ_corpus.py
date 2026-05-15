"""Build a deterministic-CoT corpus from REAL train.csv cipher problems.

For each real cipher problem (excluding held_out_real):
  1. Parse the prompt into (demos, query)
  2. Derive σ from demos + known answer (deterministic; consistency verified)
  3. Write a base-style CoT trace using cot_writer.write_cot()
  4. Save as JSONL row {id, prompt, teacher_cot, answer, correct: True}

Skips problems where σ is inconsistent (would indicate parse error; should be ≪ 1%).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
csv.field_size_limit(sys.maxsize)

from cipher_plan.data.cot_writer import write_cot  # noqa: E402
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
    print(f"Cipher problems available (train.csv minus held_out_real): {len(train_eligible)}")

    in_path = REPO / "dataset" / "train.csv"
    out_path = REPO / "cipher_plan" / "data" / "corpora" / "determ_train_cot.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_written = 0
    n_inconsistent = 0
    n_query_uncovered = 0
    with in_path.open() as fin, out_path.open("w") as fout:
        r = csv.DictReader(fin)
        for row in r:
            if row["id"] not in train_eligible:
                continue
            try:
                problem = parse_problem(row["prompt"], row["answer"])
                sigma, consistent, _coverage = derive_sigma(problem)
            except (AssertionError, ValueError) as e:
                n_inconsistent += 1
                continue
            if not consistent:
                n_inconsistent += 1
                continue
            # Check all query letters have a mapping
            query_letters = {c for c in problem.query if c.isalpha()}
            if not query_letters.issubset(sigma.keys()):
                n_query_uncovered += 1
                continue
            cot = write_cot(problem, sigma, answer=problem.answer)
            fout.write(json.dumps({
                "id": row["id"],
                "prompt": row["prompt"],
                "teacher_cot": cot,
                "answer": row["answer"].strip(),
                "correct": True,
            }) + "\n")
            n_written += 1

    print(f"Wrote {n_written} deterministic-CoT examples")
    print(f"Skipped {n_inconsistent} (σ inconsistent — usually demo parse issues)")
    print(f"Skipped {n_query_uncovered} (query has letters not in demos — can't decrypt)")
    print(f"Output: {out_path}")


if __name__ == "__main__":
    main()
