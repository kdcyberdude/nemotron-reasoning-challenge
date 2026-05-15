"""Tests for ahc.compose."""
import json
from pathlib import Path

import pandas as pd

from all_hard_categories_plan.ahc import compose
from all_hard_categories_plan.ahc.categories import Category


def _make_real_splits(tmp_path: Path) -> Path:
    """Build minimal per-category train_<cat>.parquet files."""
    splits = tmp_path / "splits"
    splits.mkdir()
    for cat in Category:
        df = pd.DataFrame([
            {"id": f"r_{cat.value}_{i}", "prompt": f"real prompt {cat.value} #{i}", "answer": str(i), "category": cat.value}
            for i in range(50)
        ])
        df.to_parquet(splits / f"train_{cat.value}.parquet", index=False)
    return splits


def test_compose_synth_only(tmp_path):
    out = tmp_path / "train.jsonl"
    recipe = {c.value: {"synth": 10, "real": 0} for c in Category}
    n = compose.build(recipe=recipe, out_path=out, splits_dir=_make_real_splits(tmp_path), seed=42)
    assert n == 60
    lines = [json.loads(l) for l in out.read_text().splitlines()]
    assert len(lines) == 60
    assert all(l["source"] == "synth" for l in lines)


def test_compose_synth_plus_real(tmp_path):
    out = tmp_path / "train.jsonl"
    recipe = {c.value: {"synth": 5, "real": 5} for c in Category}
    n = compose.build(recipe=recipe, out_path=out, splits_dir=_make_real_splits(tmp_path), seed=7)
    assert n == 60
    lines = [json.loads(l) for l in out.read_text().splitlines()]
    by_src = {}
    for l in lines:
        by_src.setdefault(l["source"], 0)
        by_src[l["source"]] += 1
    assert by_src == {"synth": 30, "real": 30}


def test_compose_deterministic(tmp_path):
    out1 = tmp_path / "t1.jsonl"
    out2 = tmp_path / "t2.jsonl"
    recipe = {c.value: {"synth": 5, "real": 5} for c in Category}
    sd = _make_real_splits(tmp_path)
    compose.build(recipe=recipe, out_path=out1, splits_dir=sd, seed=99)
    compose.build(recipe=recipe, out_path=out2, splits_dir=sd, seed=99)
    assert out1.read_text() == out2.read_text()


def test_compose_easy_anchor_optional(tmp_path):
    splits = _make_real_splits(tmp_path)
    easy = tmp_path / "easy.parquet"
    pd.DataFrame([
        {"id": f"e{i}", "prompt": f"easy {i}", "answer": str(i), "category": "gravity"}
        for i in range(30)
    ]).to_parquet(easy, index=False)
    out = tmp_path / "t.jsonl"
    recipe = {c.value: {"synth": 5, "real": 5} for c in Category}
    n = compose.build(recipe=recipe, out_path=out, splits_dir=splits, easy_pool=easy, easy_count=10, seed=1)
    assert n == 70
    lines = [json.loads(l) for l in out.read_text().splitlines()]
    assert sum(1 for l in lines if l["source"] == "easy") == 10
