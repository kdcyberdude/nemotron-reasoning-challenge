import json
from pathlib import Path
from cryptag.splits import build_splits


def test_build_splits_deterministic(tmp_path):
    out1 = build_splits(seed=42, out_dir=tmp_path / "a")
    out2 = build_splits(seed=42, out_dir=tmp_path / "b")
    assert out1["guess_train"] == out2["guess_train"]
    assert out1["guess_val"] == out2["guess_val"]
    assert out1["guess_test"] == out2["guess_test"]


def test_build_splits_disjoint_and_complete(tmp_path):
    out = build_splits(seed=42, out_dir=tmp_path)
    all_ids = out["guess_train"] + out["guess_val"] + out["guess_test"]
    assert len(set(all_ids)) == len(all_ids), "duplicate ids across splits"
    assert len(all_ids) == 164, f"expected 164 total ids, got {len(all_ids)}"


def test_build_splits_stratified_by_query_op(tmp_path):
    out = build_splits(seed=42, out_dir=tmp_path)
    by_op_total = out["_op_counts_total"]
    by_op_train = out["_op_counts_train"]
    by_op_val = out["_op_counts_val"]
    by_op_test = out["_op_counts_test"]
    for op, total in by_op_total.items():
        if total >= 5:
            assert by_op_train.get(op, 0) >= 1, f"op {op!r} missing from train"
            assert by_op_val.get(op, 0) >= 1, f"op {op!r} missing from val"
            assert by_op_test.get(op, 0) >= 1, f"op {op!r} missing from test"
