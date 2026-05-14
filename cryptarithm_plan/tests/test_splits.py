import pandas as pd
from crypta.splits import make_splits


def test_splits_are_deterministic_and_disjoint(tmp_path):
    df = pd.DataFrame(
        {
            "id": [f"id{i:03d}" for i in range(100)],
            "n_distinct_symbols": [2] * 30 + [5] * 30 + [12] * 40,
            "subtype": ["deduce"] * 50 + ["guess"] * 50,
        }
    )
    parq = tmp_path / "c.parquet"
    df.to_parquet(parq)

    s1 = make_splits(parq, holdout_frac=0.30, val_frac_of_holdout=0.50, seed=42)
    s2 = make_splits(parq, holdout_frac=0.30, val_frac_of_holdout=0.50, seed=42)
    assert s1["train"] == s2["train"]
    assert s1["holdout_test"] == s2["holdout_test"]
    assert s1["holdout_val"] == s2["holdout_val"]

    all_ids = set(s1["train"]) | set(s1["holdout_val"]) | set(s1["holdout_test"])
    assert len(all_ids) == 100
    assert not (set(s1["train"]) & set(s1["holdout_test"]))
    assert not (set(s1["train"]) & set(s1["holdout_val"]))
    assert not (set(s1["holdout_test"]) & set(s1["holdout_val"]))


def test_splits_stratify_by_symbol_bucket(tmp_path):
    df = pd.DataFrame(
        {
            "id": [f"id{i:03d}" for i in range(300)],
            "n_distinct_symbols": [2] * 100 + [5] * 100 + [12] * 100,
            "subtype": ["deduce"] * 300,
        }
    )
    parq = tmp_path / "c.parquet"
    df.to_parquet(parq)
    s = make_splits(parq, holdout_frac=0.30, val_frac_of_holdout=0.50, seed=1)

    train_buckets = df.loc[df["id"].isin(s["train"]), "n_distinct_symbols"].value_counts()
    test_buckets = df.loc[df["id"].isin(s["holdout_test"]), "n_distinct_symbols"].value_counts()
    for k in (2, 5, 12):
        assert k in train_buckets.index
        assert k in test_buckets.index


def test_holdout_guess_is_subset_of_held_out(tmp_path):
    df = pd.DataFrame(
        {
            "id": [f"id{i}" for i in range(50)],
            "n_distinct_symbols": [3] * 25 + [12] * 25,
            "subtype": ["deduce"] * 30 + ["guess"] * 20,
        }
    )
    parq = tmp_path / "c.parquet"
    df.to_parquet(parq)
    s = make_splits(parq, holdout_frac=0.50, val_frac_of_holdout=0.50, seed=0)
    held_out = set(s["holdout_val"]) | set(s["holdout_test"])
    assert set(s["holdout_guess"]).issubset(held_out)
