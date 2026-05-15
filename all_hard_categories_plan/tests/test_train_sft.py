"""Tests for ahc.train_sft.

Tests cover the no-GPU surface: config parsing, format_row, load_rows.
Actual training is exercised separately by axis jobs.
"""
from pathlib import Path

import pandas as pd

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


def test_format_row_builds_user_and_assistant_text():
    row = {"prompt": "What is 2+2?", "answer": "4"}
    out = train_sft.format_row(row)
    assert "What is 2+2?" in out["user_text"]
    assert train_sft.BOXED_SUFFIX in out["user_text"]
    assert out["assistant_text"] == "\\boxed{4}"


def test_load_config_round_trips(tmp_path):
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(f"""
exp_id: test_exp
model: nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
data: {tmp_path}/train.parquet
output_dir: {tmp_path}/runs/test_exp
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
""")
    cfg = train_sft.load_config(cfg_path)
    assert cfg.exp_id == "test_exp"
    assert cfg.lora.r == 32
    assert cfg.lora.alpha == 64
    assert cfg.lora.dropout == 0.0
    assert cfg.training.learning_rate == 2e-4
    assert cfg.training.lr_scheduler_type == "cosine"
    assert cfg.training.max_grad_norm == 1.0
    assert cfg.training.weight_decay == 0.0
    assert cfg.training.optim == "adamw_torch"
    assert "q_proj" in cfg.lora.target_modules


def test_load_rows_from_parquet(tmp_path):
    train_p = _make_train_data(tmp_path)
    rows = train_sft.load_rows(train_p)
    assert len(rows) == 3
    assert {"prompt", "answer"} <= set(rows[0].keys())
    assert rows[0]["prompt"] == "P1"
    assert rows[0]["answer"] == "cat"


def test_load_rows_from_jsonl(tmp_path):
    import json
    p = tmp_path / "data.jsonl"
    with open(p, "w") as f:
        for r in [{"prompt": "p1", "answer": "a1"}, {"prompt": "p2", "answer": "a2"}]:
            f.write(json.dumps(r) + "\n")
    rows = train_sft.load_rows(p)
    assert len(rows) == 2
    assert rows[1]["prompt"] == "p2"
