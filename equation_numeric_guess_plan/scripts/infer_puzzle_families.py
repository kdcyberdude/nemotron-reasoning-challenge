"""Per-puzzle family fit: which candidate family explains all k example equations?

For each deduce puzzle, take the k example (a, b, rhs) tuples, test every
candidate family from CANDIDATES, and record the families that match ALL k.
Then aggregate counts to surface the dataset's actual operator-family inventory.

This is the *correct* Phase 0 analysis given that operator symbols are
arbitrary per puzzle (the symbol is just a placeholder for whatever rule
the example block defines).
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from equation_numeric_guess_plan.scripts.infer_operator_semantics import CANDIDATES, evaluate_candidate

REPO = Path(__file__).resolve().parents[2]
CLASSIFIED = REPO / "equation_numeric_guess_plan/data/train_classified.parquet"
OUT = REPO / "equation_numeric_guess_plan/data/puzzle_family_audit.json"


def fit_families(tuples: list[tuple[str, str, str]]) -> list[str]:
    """Return the list of CANDIDATE families that match *all* tuples."""
    families = []
    for name in CANDIDATES:
        n_match, n_total = evaluate_candidate(name, tuples)
        if n_total > 0 and n_match == n_total:
            families.append(name)
    return families


def main() -> None:
    df = pd.read_parquet(CLASSIFIED)

    # Restrict to deduce puzzles for the per-puzzle fit; guess puzzles have
    # unseen probe so the example block alone is what we can fit.
    family_counts_total: Counter[str] = Counter()
    family_counts_unique: Counter[str] = Counter()
    family_counts_deduce: Counter[str] = Counter()
    family_counts_guess: Counter[str] = Counter()
    unique_counts: Counter[int] = Counter()   # how many families fit per puzzle
    unsolved: list[str] = []                  # ids where no family fit

    rule_signatures: Counter[str] = Counter()

    for _, row in df.iterrows():
        examples = row["examples_json"]
        tuples = [(ex["operands"][0], ex["operands"][1], ex["rhs"]) for ex in examples]
        fits = fit_families(tuples)
        unique_counts[len(fits)] += 1

        if not fits:
            unsolved.append(row["id"])
            continue

        # Track in aggregate
        for fam in fits:
            family_counts_total[fam] += 1
        if len(fits) == 1:
            family_counts_unique[fits[0]] += 1

        target = family_counts_deduce if row["subtype"] == "deduce" else family_counts_guess
        for fam in fits:
            target[fam] += 1

        rule_signatures["|".join(sorted(fits))] += 1

    summary = {
        "n_total_puzzles": int(len(df)),
        "unique_fits_distribution": dict(unique_counts),
        "n_unsolved": len(unsolved),
        "unsolved_first_20": unsolved[:20],
        "family_counts_total": dict(family_counts_total.most_common()),
        "family_counts_unique_fit": dict(family_counts_unique.most_common()),
        "family_counts_deduce_subtype": dict(family_counts_deduce.most_common()),
        "family_counts_guess_subtype": dict(family_counts_guess.most_common()),
        "rule_signatures_top20": dict(rule_signatures.most_common(20)),
    }
    OUT.write_text(json.dumps(summary, indent=2))

    print(f"wrote {OUT}")
    print(f"total puzzles: {len(df)}, unsolved: {len(unsolved)}")
    print()
    print("how many families fit per puzzle:")
    for k, n in sorted(unique_counts.items()):
        pct = n / len(df) * 100
        print(f"  {k} families fit: {n} puzzles ({pct:.1f}%)")
    print()
    print("families that uniquely solve a puzzle (top 20):")
    for fam, n in family_counts_unique.most_common(20):
        print(f"  {fam:>20}: {n}")
    print()
    print("most common rule signatures (top 10) — '|' joins simultaneously-fitting families:")
    for sig, n in rule_signatures.most_common(10):
        print(f"  {n:>4}× {sig}")


if __name__ == "__main__":
    main()
