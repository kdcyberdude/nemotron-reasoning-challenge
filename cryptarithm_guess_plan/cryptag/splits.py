"""Stratified train/val/test split for the 164 cryptarithm_guess rows.

Stratification key: query operator (the operator char on the query line).
Ratios: 70 / 15 / 15.

Output: JSON with id lists and per-operator counts.
"""
from __future__ import annotations
import json
import random
from collections import defaultdict
from pathlib import Path
import pandas as pd

# Operator chars — keep in sync with cryptag.parse.OP_CHARS (Task 2 will create that).
# For Task 6 we hardcode the same 10 chars so we don't depend on Task 2 landing first.
OP_CHARS = set("+-*/%|&^<>")


def _extract_query_op(prompt: str) -> str | None:
    if "Now, determine the result for:" not in prompt:
        return None
    q = prompt.split("Now, determine the result for:")[1].strip().splitlines()[0]
    ops = [c for c in q if c in OP_CHARS]
    return ops[0] if ops else None


def build_splits(seed: int = 42, out_dir: Path | None = None) -> dict:
    repo = Path(__file__).resolve().parent.parent.parent
    train = pd.read_csv(repo / "dataset/train.csv")
    cats = pd.read_csv(repo / "dataset/train_categories.csv")
    g = train.merge(cats[["id", "category"]], on="id", how="left")
    g = g[g["category"] == "cryptarithm_guess"].copy()
    g["query_op"] = g["prompt"].apply(_extract_query_op)
    # Rows whose query is fully ciphered have no extractable op char.
    # Group them under sentinel '?' so they're still included in the split.
    g["query_op"] = g["query_op"].fillna("?")

    rng = random.Random(seed)
    by_op: dict[str, list[str]] = defaultdict(list)
    for _, row in g.iterrows():
        by_op[row["query_op"]].append(row["id"])

    train_ids: list[str] = []
    val_ids: list[str] = []
    test_ids: list[str] = []
    for op, ids in by_op.items():
        ids = sorted(ids)
        rng.shuffle(ids)
        n = len(ids)
        n_test = max(1, round(n * 0.15))
        n_val = max(1, round(n * 0.15))
        n_train = n - n_test - n_val
        if n_train < 1:
            n_train = 1
            n_val = max(0, n_val - 1)
        test_ids.extend(ids[:n_test])
        val_ids.extend(ids[n_test:n_test + n_val])
        train_ids.extend(ids[n_test + n_val:])

    def counts(ids: list[str]) -> dict[str, int]:
        c: dict[str, int] = defaultdict(int)
        for i in ids:
            row = g[g["id"] == i].iloc[0]
            c[row["query_op"]] += 1
        return dict(c)

    out = {
        "guess_train": sorted(train_ids),
        "guess_val": sorted(val_ids),
        "guess_test": sorted(test_ids),
        "_op_counts_total": {op: len(ids) for op, ids in by_op.items()},
        "_op_counts_train": counts(train_ids),
        "_op_counts_val": counts(val_ids),
        "_op_counts_test": counts(test_ids),
        "_seed": seed,
        "_n_total": len(g),
    }
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "guess_splits.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    repo = Path(__file__).resolve().parent.parent.parent
    out_dir = repo / "cryptarithm_guess_plan/data/splits"
    out = build_splits(seed=42, out_dir=out_dir)
    print(f"Splits written to {out_dir}/guess_splits.json")
    print(f"Train/val/test sizes: {len(out['guess_train'])}/{len(out['guess_val'])}/{len(out['guess_test'])}")
