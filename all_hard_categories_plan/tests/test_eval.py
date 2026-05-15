"""Tests for ahc.eval (Mock backend only; HF/vLLM are GPU/integration-tested)."""
import json
from pathlib import Path

import pandas as pd

from all_hard_categories_plan.ahc.eval import MockBackend, run_eval


def _make_split(tmp_path: Path) -> Path:
    df = pd.DataFrame([
        {"id": "1", "prompt": "P1", "answer": "cat", "category": "cipher"},
        {"id": "2", "prompt": "P2", "answer": "dog", "category": "cipher"},
        {"id": "3", "prompt": "P3", "answer": "00001111", "category": "bit_manipulation"},
    ])
    p = tmp_path / "split.parquet"
    df.to_parquet(p, index=False)
    return p


def test_run_eval_with_mock_backend(tmp_path):
    split = _make_split(tmp_path)
    out = tmp_path / "eval.json"
    backend = MockBackend(completions={
        "P1": "Final answer: \\boxed{cat}",
        "P2": "Final answer: \\boxed{cat}",
        "P3": "Final: \\boxed{00001111}",
    })
    run_eval(split=split, backend=backend, output=out, exp_id="test_exp")
    result = json.loads(out.read_text())
    assert result["exp_id"] == "test_exp"
    assert result["overall"]["correct"] == 2
    assert result["overall"]["total"] == 3
    assert result["by_category"]["cipher"]["correct"] == 1
    assert result["by_category"]["bit_manipulation"]["correct"] == 1


def test_run_eval_writes_per_row_predictions(tmp_path):
    split = _make_split(tmp_path)
    out = tmp_path / "eval.json"
    backend = MockBackend(completions={"P1": "\\boxed{cat}", "P2": "\\boxed{cat}", "P3": "\\boxed{00001111}"})
    run_eval(split=split, backend=backend, output=out, exp_id="t", store_per_row=True)
    result = json.loads(out.read_text())
    assert "rows" in result
    assert len(result["rows"]) == 3
    assert all("model_output" in r and "extracted" in r and "correct" in r for r in result["rows"])
