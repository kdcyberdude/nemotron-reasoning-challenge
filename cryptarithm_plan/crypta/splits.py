"""Rule-family / template-stratified holdout split generation.

Phase-1 reality: the solver's grammar is too narrow to assign meaningful
rule_signatures to most puzzles (~98% land in UNKNOWN_OPERATOR). Until
the grammar is expanded in Phase 1.5, we stratify by `n_distinct_symbols`
quartile — which cleanly separates Template A (operator-inference,
low symbol count) from Template B (symbol-substitution, high symbol
count) — and do a deterministic 70/15/15 split inside each stratum.

When solver coverage improves we'll swap stratify_by from
`n_distinct_symbols_bucket` to `rule_signature` without touching this
file's caller-visible API.
"""
from __future__ import annotations
import argparse
import json
import random
from pathlib import Path
import pandas as pd


def _bucket_symbol_count(n: int) -> str:
    if n <= 3:
        return "template_a_low_sym"
    if n <= 6:
        return "mid_sym"
    return "template_b_high_sym"


def make_splits(
    classified_parquet: Path,
    holdout_frac: float = 0.30,
    val_frac_of_holdout: float = 0.50,
    seed: int = 42,
) -> dict[str, list[str]]:
    """Stratified split of classified cryptarithm puzzles.

    Returns dict with id-lists per split:
      train (70%), holdout_val (15%), holdout_test (15%),
      and a guess subset overlay for the OOD/abstention stratum.
    """
    df = pd.read_parquet(classified_parquet)
    required = {"id", "n_distinct_symbols", "subtype"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"classified parquet missing columns: {missing}")

    df = df.copy()
    df["bucket"] = df["n_distinct_symbols"].apply(_bucket_symbol_count)

    rng = random.Random(seed)
    train_ids: list[str] = []
    val_ids: list[str] = []
    test_ids: list[str] = []
    for bucket, group in df.groupby("bucket"):
        ids = group["id"].astype(str).tolist()
        rng.shuffle(ids)
        n = len(ids)
        n_holdout = max(1, int(n * holdout_frac))
        n_val = max(1, int(n_holdout * val_frac_of_holdout))
        val_ids.extend(ids[:n_val])
        test_ids.extend(ids[n_val : n_val + (n_holdout - n_val)])
        train_ids.extend(ids[n_holdout:])

    test_id_set = set(test_ids)
    val_id_set = set(val_ids)
    held_out = test_id_set | val_id_set
    guess_ids = (
        df[df["id"].astype(str).isin(held_out) & (df["subtype"] == "guess")]["id"]
        .astype(str)
        .tolist()
    )

    return {
        "train": sorted(train_ids),
        "holdout_val": sorted(val_ids),
        "holdout_test": sorted(test_ids),
        "holdout_guess": sorted(guess_ids),
        "_meta": {
            "seed": seed,
            "holdout_frac": holdout_frac,
            "val_frac_of_holdout": val_frac_of_holdout,
            "stratify_by": "n_distinct_symbols_bucket",
            "bucket_sizes": df["bucket"].value_counts().to_dict(),
        },
    }


def write_splits(splits: dict, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(splits, indent=2, default=str))


def materialize(splits: dict, classified_parquet: Path, split_name: str, out_path: Path) -> None:
    """Write a single named split as parquet (subset of classified rows)."""
    df = pd.read_parquet(classified_parquet)
    ids = set(splits[split_name])
    sub = df[df["id"].astype(str).isin(ids)].reset_index(drop=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sub.to_parquet(out_path, index=False)


def _cli() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--classified",
        type=Path,
        default=Path("data/crypta_train_classified.parquet"),
    )
    ap.add_argument("--out", type=Path, default=Path("data/crypta_splits.json"))
    ap.add_argument(
        "--materialize-dir",
        type=Path,
        default=Path("data/splits"),
        help="Write each split as a parquet here",
    )
    ap.add_argument("--holdout-frac", type=float, default=0.30)
    ap.add_argument("--val-frac-of-holdout", type=float, default=0.50)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    splits = make_splits(
        args.classified,
        holdout_frac=args.holdout_frac,
        val_frac_of_holdout=args.val_frac_of_holdout,
        seed=args.seed,
    )
    write_splits(splits, args.out)
    print(f"Wrote {args.out}")
    for name in ["train", "holdout_val", "holdout_test", "holdout_guess"]:
        print(f"  {name}: {len(splits[name])}")
    print(f"  bucket_sizes: {splits['_meta']['bucket_sizes']}")

    if args.materialize_dir:
        for name in ["train", "holdout_val", "holdout_test", "holdout_guess"]:
            out = args.materialize_dir / f"{name}.parquet"
            materialize(splits, args.classified, name, out)
            print(f"  materialized {out}")


if __name__ == "__main__":
    _cli()
