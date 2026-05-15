import json
from pathlib import Path

import pandas as pd

from crypta.sft_dataset import build, _bucket


def test_bucket_boundaries():
    assert _bucket(1) == "template_a_low"
    assert _bucket(3) == "template_a_low"
    assert _bucket(4) == "mid"
    assert _bucket(6) == "mid"
    assert _bucket(7) == "template_b_high"
    assert _bucket(13) == "template_b_high"


def test_build_keeps_only_verified_rows_in_target_splits(tmp_path: Path):
    classified = pd.DataFrame(
        [
            {"id": "a", "prompt": "P_a", "answer": "10", "n_distinct_symbols": 2, "rule_signature": "?", "subtype": "guess"},
            {"id": "b", "prompt": "P_b", "answer": "20", "n_distinct_symbols": 12, "rule_signature": "?", "subtype": "guess"},
            {"id": "c", "prompt": "P_c", "answer": "30", "n_distinct_symbols": 3, "rule_signature": "?", "subtype": "guess"},
            {"id": "d", "prompt": "P_d", "answer": "40", "n_distinct_symbols": 11, "rule_signature": "?", "subtype": "guess"},
        ]
    )
    cparq = tmp_path / "classified.parquet"
    classified.to_parquet(cparq)

    splits = {
        "train": ["a", "b"],
        "holdout_val": ["c"],
        "holdout_test": ["d"],
        "_meta": {},
    }
    splits_json = tmp_path / "splits.json"
    splits_json.write_text(json.dumps(splits))

    trace_dir = tmp_path / "traces"
    trace_dir.mkdir()
    (trace_dir / "a.txt").write_text("...solve...\\boxed{10}")    # train, verified -> kept
    (trace_dir / "b.txt").write_text("...solve...\\boxed{999}")  # train, wrong -> dropped
    (trace_dir / "c.txt").write_text("\\boxed{30}")               # val, would verify but excluded by split
    # d missing trace entirely

    out = tmp_path / "sft.jsonl"
    stats = build(
        classified_parquet=cparq,
        splits_json=splits_json,
        trace_dir=trace_dir,
        out_path=out,
        splits_to_include=("train",),
    )
    assert stats["n_eligible_split"] == 2
    assert stats["n_unverified_dropped"] == 1
    assert stats["n_kept"] == 1
    assert stats["by_bucket"]["template_a_low"] == 1
    assert stats["by_bucket"]["template_b_high"] == 0

    rows = [json.loads(ln) for ln in out.read_text().splitlines() if ln.strip()]
    assert len(rows) == 1
    assert rows[0]["id"] == "a"
    assert rows[0]["messages"][0]["role"] == "user"
    assert rows[0]["messages"][1]["role"] == "assistant"
    assert "\\boxed{10}" in rows[0]["messages"][1]["content"]
    # Boxed suffix appended to user message
    assert "boxed" in rows[0]["messages"][0]["content"].lower()


def test_build_no_verify_keeps_unverified_rows(tmp_path: Path):
    classified = pd.DataFrame(
        [{"id": "a", "prompt": "P_a", "answer": "10", "n_distinct_symbols": 2, "rule_signature": "?", "subtype": "guess"}]
    )
    cparq = tmp_path / "c.parquet"
    classified.to_parquet(cparq)
    splits_json = tmp_path / "s.json"
    splits_json.write_text(json.dumps({"train": ["a"], "_meta": {}}))
    trace_dir = tmp_path / "t"
    trace_dir.mkdir()
    (trace_dir / "a.txt").write_text("\\boxed{wrong}")

    out = tmp_path / "sft.jsonl"
    stats = build(cparq, splits_json, trace_dir, out, splits_to_include=("train",), verify_against_gold=False)
    assert stats["n_kept"] == 1
    assert stats["n_unverified_dropped"] == 0


def test_build_no_traces_keeps_nothing(tmp_path: Path):
    classified = pd.DataFrame(
        [{"id": "a", "prompt": "P", "answer": "10", "n_distinct_symbols": 2, "rule_signature": "?", "subtype": "guess"}]
    )
    cparq = tmp_path / "c.parquet"
    classified.to_parquet(cparq)
    splits_json = tmp_path / "s.json"
    splits_json.write_text(json.dumps({"train": ["a"], "_meta": {}}))
    trace_dir = tmp_path / "empty"
    trace_dir.mkdir()
    out = tmp_path / "sft.jsonl"
    stats = build(cparq, splits_json, trace_dir, out, splits_to_include=("train",))
    assert stats["n_kept"] == 0
    assert stats["n_missing_trace"] == 1
