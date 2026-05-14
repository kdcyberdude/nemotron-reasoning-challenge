"""Tests for ahc.train_sft.

Tests cover the no-GPU surface: config parsing, dataset formatting, output
directory creation. Actual training is exercised separately by axis jobs.
"""
import json
from pathlib import Path

import pandas as pd
import pytest

from all_hard_categories_plan.ahc import train_sft


def _make_train_data(tmp_path: Path) -> Path:
    df = pd.DataFrame([
        {"id": "a", "prompt": "P1", "answer": "cat", "category": "cipher"},
        {"id": "b", "prompt": "P2", "answer": "dog", "category": "cipher"},
        {"id": "c", "prompt": "P3", "answer": "00001111", "category": "bit_manipulation"},
    ])
    p = tmp_path / "train.parquet"
    df.to_parquet(p, index=False)
    return p


def test_format_row_appends_boxed_answer():
    row = {"prompt": "What is 2+2?", "answer": "4"}
    out = train_sft.format_row(row)
    assert out["text"].startswith("What is 2+2?")
    assert "\\boxed{4}" in out["text"]


def test_load_config_round_trips(tmp_path):
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("""
exp_id: test_exp
model: nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
data: {tmp_dir}/train.parquet
output_dir: {tmp_dir}/runs/test_exp
lora:
  r: 32
  alpha: 64
  target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]
training:
  num_train_epochs: 1
  per_device_train_batch_size: 2
  learning_rate: 0.0002
  gradient_accumulation_steps: 4
  warmup_ratio: 0.05
  seed: 42
""".format(tmp_dir=str(tmp_path)))
    cfg = train_sft.load_config(cfg_path)
    assert cfg.exp_id == "test_exp"
    assert cfg.lora.r == 32
    assert cfg.lora.alpha == 64
    assert "q_proj" in cfg.lora.target_modules


def test_build_dataset_columns(tmp_path):
    train_p = _make_train_data(tmp_path)
    ds = train_sft.build_dataset(train_p)
    assert len(ds) == 3
    assert "text" in ds.column_names
    assert "\\boxed{cat}" in ds[0]["text"]
