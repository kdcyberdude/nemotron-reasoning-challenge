"""Tests for ahc.filter_positives."""
import json
from pathlib import Path

import pandas as pd

from all_hard_categories_plan.ahc.filter_positives import filter_to_training_parquet


def _write_jsonl(p: Path, rows: list[dict]):
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def test_filter_keeps_only_positives(tmp_path):
    inp = tmp_path / "samples.jsonl"
    _write_jsonl(inp, [
        {"id": "1", "category": "cipher", "prompt": "p1", "gold_answer": "a", "sample_idx": 0, "completion": "good", "extracted": "a", "correct": True},
        {"id": "1", "category": "cipher", "prompt": "p1", "gold_answer": "a", "sample_idx": 1, "completion": "bad", "extracted": "x", "correct": False},
        {"id": "2", "category": "cipher", "prompt": "p2", "gold_answer": "b", "sample_idx": 0, "completion": "bad2", "extracted": None, "correct": False},
    ])
    out = tmp_path / "train.parquet"
    summary = filter_to_training_parquet(inp, out)
    assert summary["positives_found"] == 1
    assert summary["kept_for_training"] == 1
    df = pd.read_parquet(out)
    assert len(df) == 1
    assert df.iloc[0]["completion"] == "good"
    assert df.iloc[0]["answer"] == "a"


def test_filter_keep_top_k_per_prompt(tmp_path):
    inp = tmp_path / "samples.jsonl"
    rows = []
    for k in range(5):
        rows.append({"id": "1", "category": "x", "prompt": "p", "gold_answer": "a", "sample_idx": k, "completion": f"c{k}", "extracted": "a", "correct": True})
    _write_jsonl(inp, rows)
    out = tmp_path / "t.parquet"
    summary = filter_to_training_parquet(inp, out, keep_top_k_per_prompt=2)
    df = pd.read_parquet(out)
    assert len(df) == 2
    assert summary["positives_found"] == 5
    assert summary["kept_for_training"] == 2


def test_filter_recall_metric(tmp_path):
    inp = tmp_path / "s.jsonl"
    _write_jsonl(inp, [
        {"id": "1", "category": "c", "prompt": "p1", "gold_answer": "a", "sample_idx": 0, "completion": "x", "extracted": "a", "correct": True},
        {"id": "1", "category": "c", "prompt": "p1", "gold_answer": "a", "sample_idx": 1, "completion": "y", "extracted": "z", "correct": False},
        {"id": "2", "category": "c", "prompt": "p2", "gold_answer": "b", "sample_idx": 0, "completion": "no", "extracted": "z", "correct": False},
    ])
    out = tmp_path / "t.parquet"
    summary = filter_to_training_parquet(inp, out)
    assert summary["by_category"]["c"]["recall_at_k"] == 0.5  # 1 of 2 unique prompts had a positive


def test_train_sft_format_uses_completion_when_present():
    from all_hard_categories_plan.ahc import train_sft
    row = {"prompt": "P", "answer": "A", "completion": "FULL_COT_HERE\\boxed{A}.</think>"}
    out = train_sft.format_row(row)
    assert out["assistant_text"] == "FULL_COT_HERE\\boxed{A}.</think>"


def test_train_sft_format_falls_back_to_boxed_answer_without_completion():
    from all_hard_categories_plan.ahc import train_sft
    row = {"prompt": "P", "answer": "42"}
    out = train_sft.format_row(row)
    assert out["assistant_text"] == "\\boxed{42}"


def test_load_rows_picks_up_completion_column(tmp_path):
    from all_hard_categories_plan.ahc import train_sft
    df = pd.DataFrame([
        {"prompt": "p", "answer": "a", "completion": "full"},
        {"prompt": "q", "answer": "b", "completion": "more"},
    ])
    p = tmp_path / "t.parquet"
    df.to_parquet(p, index=False)
    rows = train_sft.load_rows(p)
    assert "completion" in rows[0]
    assert rows[0]["completion"] == "full"
