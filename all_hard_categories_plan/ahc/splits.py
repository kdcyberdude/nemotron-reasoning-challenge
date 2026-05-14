"""Deterministic id-hash real-holdout splitter.

Reads dataset/train.csv + dataset/train_categories.csv, splits each hard
category into a held-out parquet (target 200 rows; capped at 30% of the
category) and a train parquet (the remainder). Holdout selection is a
hash(seed, id) bucket — fully deterministic, reproducible across runs.
"""
from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .categories import Category


@dataclass(frozen=True)
class _Row:
    id: str
    prompt: str
    answer: str
    category: str


def _read_rows(train_csv: Path, categories_csv: Path) -> list[_Row]:
    cat_map: dict[str, str] = {}
    with open(categories_csv, newline="") as f:
        for row in csv.DictReader(f):
            cat_map[row["id"]] = row["category"]
    rows: list[_Row] = []
    with open(train_csv, newline="") as f:
        for row in csv.DictReader(f):
            cat = cat_map.get(row["id"])
            if cat is None:
                continue
            rows.append(_Row(id=row["id"], prompt=row["prompt"], answer=row["answer"], category=cat))
    return rows


def _hash_bucket(seed: int, pid: str, n_buckets: int = 1000) -> int:
    h = hashlib.md5(f"{seed}:{pid}".encode()).hexdigest()
    return int(h[:8], 16) % n_buckets


def build_splits(
    train_csv: Path,
    categories_csv: Path,
    out_dir: Path,
    holdout_target: int = 200,
    holdout_cap_frac: float = 0.30,
    seed: int = 20260515,
) -> dict:
    """Materialise per-category train/holdout parquets and a manifest.json.

    Returns the manifest dict (also written to disk).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = _read_rows(train_csv, categories_csv)
    hard_set = {c.value for c in Category}
    by_cat: dict[str, list[_Row]] = {c: [] for c in hard_set}
    for r in rows:
        if r.category in hard_set:
            by_cat[r.category].append(r)

    per_cat: dict[str, dict] = {}
    for cat in Category:
        cat_rows = by_cat[cat.value]
        n_total = len(cat_rows)
        if n_total == 0:
            per_cat[cat.value] = {"total": 0, "train": 0, "holdout": 0}
            continue
        target = min(holdout_target, int(n_total * holdout_cap_frac))
        # Sort rows by hash bucket (deterministic), take the lowest `target` for holdout.
        scored = sorted(cat_rows, key=lambda r: _hash_bucket(seed, r.id))
        holdout = scored[:target]
        train = scored[target:]
        train_df = pd.DataFrame(
            [{"id": r.id, "prompt": r.prompt, "answer": r.answer, "category": r.category} for r in train]
        )
        holdout_df = pd.DataFrame(
            [{"id": r.id, "prompt": r.prompt, "answer": r.answer, "category": r.category} for r in holdout]
        )
        train_df.to_parquet(out_dir / f"train_{cat.value}.parquet", index=False)
        holdout_df.to_parquet(out_dir / f"holdout_{cat.value}.parquet", index=False)
        per_cat[cat.value] = {"total": n_total, "train": len(train), "holdout": len(holdout)}

    manifest = {
        "seed": seed,
        "holdout_target": holdout_target,
        "holdout_cap_frac": holdout_cap_frac,
        "per_category": per_cat,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest
