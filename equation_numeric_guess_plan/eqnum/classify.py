"""Parse equation_numeric_* prompts from train.csv into structured rows.

Wonderland-framed prompts contain:
- A constant header sentence.
- A block of `A<op>B = RHS` example equations.
- A probe line `Now, determine the result for: A<op>B`.

This module exposes:
- `parse_prompt(prompt)` → structured fields (k, examples, probe).
- `classify_row(row, category)` → classifier-ready dict.
- `main()` CLI: walks train.csv + train_categories.csv → parquet.
"""
from __future__ import annotations

import argparse
import csv
import re
from collections import Counter
from pathlib import Path

import pandas as pd

# Surface frame is constant.
_FRAME_RE = re.compile(
    r"In Alice's Wonderland, a secret set of transformation rules is applied to equations\."
)
# Probe line: "Now, determine the result for: <probe_lhs>".
_PROBE_RE = re.compile(r"Now, determine the result for:\s*(\S+)\s*$", re.MULTILINE)
# An example line: <digits><op><digits> = <rhs>.
# The operator is a single non-digit, non-whitespace, non-equals character.
_EQUATION_RE = re.compile(
    r"^\s*(\d+)\s*([^\s\d=])\s*(\d+)\s*=\s*(\S+)\s*$",
    re.MULTILINE,
)
# Probe LHS: <digits><op><digits>.
_OP_IN_EXPR_RE = re.compile(r"^(\d+)([^\s\d])(\d+)$")


def parse_prompt(prompt: str) -> dict:
    """Return structured fields for one equation_numeric_* prompt.

    Raises ValueError if the prompt doesn't match the Wonderland frame
    or no probe line / no parseable probe LHS is found.
    """
    if not _FRAME_RE.search(prompt):
        raise ValueError("prompt does not match Wonderland frame")

    examples: list[dict] = []
    for m in _EQUATION_RE.finditer(prompt):
        a, op, b, rhs = m.groups()
        examples.append({
            "lhs": f"{a}{op}{b}",
            "operator": op,
            "operands": (a, b),
            "rhs": rhs,
        })

    probe_match = _PROBE_RE.search(prompt)
    if not probe_match:
        raise ValueError("no probe line found")
    probe_lhs = probe_match.group(1)
    op_match = _OP_IN_EXPR_RE.match(probe_lhs)
    if not op_match:
        raise ValueError(f"could not parse probe operator from {probe_lhs!r}")
    probe_operands = (op_match.group(1), op_match.group(3))
    probe_operator = op_match.group(2)

    return {
        "k_examples": len(examples),
        "examples": examples,
        "example_operators": [ex["operator"] for ex in examples],
        "probe_lhs": probe_lhs,
        "probe_operator": probe_operator,
        "probe_operands": probe_operands,
    }


def classify_row(row: dict, category: str) -> dict:
    """Add structured columns to a raw train.csv row."""
    parsed = parse_prompt(row["prompt"])
    subtype = "deduce" if category.endswith("_deduce") else "guess"
    return {
        "id": row["id"],
        "prompt": row["prompt"],
        "answer": row["answer"],
        "category": category,
        "subtype": subtype,
        "k_examples": parsed["k_examples"],
        "probe_operator": parsed["probe_operator"],
        "probe_operands": parsed["probe_operands"],
        "example_operators": parsed["example_operators"],
        "probe_operator_unseen": parsed["probe_operator"] not in parsed["example_operators"],
        "examples_json": parsed["examples"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-csv", default="dataset/train.csv")
    ap.add_argument("--categories-csv", default="dataset/train_categories.csv")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cats: dict[str, str] = {}
    with open(args.categories_csv) as f:
        for r in csv.DictReader(f):
            cats[r["id"]] = r["category"]

    rows: list[dict] = []
    failures: list[dict] = []
    with open(args.train_csv) as f:
        for r in csv.DictReader(f):
            cat = cats.get(r["id"])
            if cat not in ("equation_numeric_deduce", "equation_numeric_guess"):
                continue
            try:
                rows.append(classify_row(r, cat))
            except Exception as e:
                failures.append({"id": r["id"], "err": str(e)})

    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)

    print(f"classified {len(df)} rows; {len(failures)} failures")
    if failures:
        print("first failure:", failures[0])
    print("subtype counts:", dict(Counter(df["subtype"])))
    print("probe operator counts:")
    for op, n in Counter(df["probe_operator"]).most_common():
        print(f"  {op!r}: {n}")
    print("flagged unseen-operator rows:", int(df["probe_operator_unseen"].sum()))


if __name__ == "__main__":
    main()
