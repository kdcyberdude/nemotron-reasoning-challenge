import json
import pandas as pd
from pathlib import Path
from scripts.crypta.eval import run_eval, EvalConfig, MockBackend


def test_run_eval_with_mock_backend(tmp_path: Path):
    df = pd.DataFrame(
        {
            "id": ["a", "b", "c"],
            "prompt": ["What is 1+1?", "What is 2+2?", "What is 3+3?"],
            "answer": ["2", "4", "6"],
            "rule_signature": ["add", "add", "add"],
            "subtype": ["deduce", "deduce", "deduce"],
        }
    )
    csv = tmp_path / "split.parquet"
    df.to_parquet(csv)

    completions = {
        "What is 1+1?": "Let me think.\n\\boxed{2}",
        "What is 2+2?": "Final answer: 4",
        "What is 3+3?": "\\boxed{7}",  # wrong
    }
    backend = MockBackend(completions)

    out_path = tmp_path / "eval.json"
    cfg = EvalConfig(split_path=csv, out_path=out_path, exp_id="TEST", max_tokens=256)
    result = run_eval(cfg, backend)

    assert result["n_total"] == 3
    assert result["n_correct"] == 2
    assert abs(result["overall_acc"] - 2 / 3) < 1e-6
    assert result["per_rule_family_acc"]["add"] == 2 / 3
    assert result["subtype_acc"]["deduce"] == 2 / 3

    # Output file matches in-memory result
    on_disk = json.loads(out_path.read_text())
    assert on_disk["overall_acc"] == result["overall_acc"]


def test_eval_records_cot_length_distribution(tmp_path: Path):
    df = pd.DataFrame(
        {
            "id": ["a", "b"],
            "prompt": ["x", "y"],
            "answer": ["1", "1"],
            "rule_signature": ["op", "op"],
            "subtype": ["deduce", "guess"],
        }
    )
    csv = tmp_path / "s.parquet"
    df.to_parquet(csv)
    completions = {
        "x": "\\boxed{1}",  # short
        "y": " ".join(["word"] * 500) + " \\boxed{1}",  # long
    }
    backend = MockBackend(completions)
    cfg = EvalConfig(split_path=csv, out_path=tmp_path / "e.json", exp_id="T", max_tokens=2048)
    result = run_eval(cfg, backend)
    assert result["cot_length_distribution"]["max"] > result["cot_length_distribution"]["p50"]
