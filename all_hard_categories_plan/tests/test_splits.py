"""Tests for ahc.splits."""
import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from all_hard_categories_plan.ahc import splits
from all_hard_categories_plan.ahc.categories import Category


def _make_fake_csvs(tmp_path: Path) -> tuple[Path, Path]:
    """Generate 100 fake puzzles per hard category (600 rows total)."""
    train_rows = []
    cat_rows = []
    for cat in Category:
        for i in range(100):
            pid = hashlib.md5(f"{cat.value}-{i}".encode()).hexdigest()[:8]
            train_rows.append({"id": pid, "prompt": f"fake prompt for {cat.value} #{i}", "answer": str(i)})
            cat_rows.append({"id": pid, "category": cat.value, "status": "rule_found"})
    train_csv = tmp_path / "train.csv"
    cat_csv = tmp_path / "train_categories.csv"
    pd.DataFrame(train_rows).to_csv(train_csv, index=False)
    pd.DataFrame(cat_rows).to_csv(cat_csv, index=False)
    return train_csv, cat_csv


def test_split_is_deterministic(tmp_path):
    train_csv, cat_csv = _make_fake_csvs(tmp_path)
    out1 = tmp_path / "splits1"
    out2 = tmp_path / "splits2"
    splits.build_splits(train_csv=train_csv, categories_csv=cat_csv, out_dir=out1, holdout_target=20, seed=1234)
    splits.build_splits(train_csv=train_csv, categories_csv=cat_csv, out_dir=out2, holdout_target=20, seed=1234)
    for cat in Category:
        a = pd.read_parquet(out1 / f"holdout_{cat.value}.parquet")
        b = pd.read_parquet(out2 / f"holdout_{cat.value}.parquet")
        assert sorted(a["id"].tolist()) == sorted(b["id"].tolist()), f"{cat.value} not deterministic"


def test_holdout_size_is_capped(tmp_path):
    train_csv, cat_csv = _make_fake_csvs(tmp_path)
    out = tmp_path / "splits"
    splits.build_splits(train_csv=train_csv, categories_csv=cat_csv, out_dir=out, holdout_target=20, seed=1)
    for cat in Category:
        df = pd.read_parquet(out / f"holdout_{cat.value}.parquet")
        assert 18 <= len(df) <= 22, f"{cat.value} holdout size {len(df)} outside expected band"


def test_no_overlap_between_train_and_holdout(tmp_path):
    train_csv, cat_csv = _make_fake_csvs(tmp_path)
    out = tmp_path / "splits"
    splits.build_splits(train_csv=train_csv, categories_csv=cat_csv, out_dir=out, holdout_target=20, seed=42)
    for cat in Category:
        train_ids = set(pd.read_parquet(out / f"train_{cat.value}.parquet")["id"])
        holdout_ids = set(pd.read_parquet(out / f"holdout_{cat.value}.parquet")["id"])
        assert train_ids.isdisjoint(holdout_ids), f"{cat.value} has train/holdout overlap"
        assert len(train_ids) + len(holdout_ids) == 100, f"{cat.value} total != 100"


def test_manifest_written(tmp_path):
    train_csv, cat_csv = _make_fake_csvs(tmp_path)
    out = tmp_path / "splits"
    splits.build_splits(train_csv=train_csv, categories_csv=cat_csv, out_dir=out, holdout_target=15, seed=7)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["seed"] == 7
    assert manifest["holdout_target"] == 15
    assert all(c.value in manifest["per_category"] for c in Category)
