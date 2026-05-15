import pandas as pd
from pathlib import Path
from cryptag.regression_monitor import build_sample, run_monitor


def test_build_sample_size_and_categories(tmp_path):
    out_path = tmp_path / "sample.parquet"
    build_sample(seed=42, out_path=out_path, per_category=50)
    df = pd.read_parquet(out_path)
    expected_cats = {"numeral", "gravity", "unit_conversion", "cipher",
                     "bit_manipulation", "equation_numeric_deduce",
                     "equation_numeric_guess", "cryptarithm_deduce"}
    assert set(df["category"].unique()) == expected_cats
    for cat in expected_cats:
        assert (df["category"] == cat).sum() == 50, f"Expected 50 rows for {cat}"
    assert len(df) == 400


def test_run_monitor_with_mock(tmp_path):
    out_path = tmp_path / "sample.parquet"
    build_sample(seed=42, out_path=out_path, per_category=2)
    from cryptag.eval import MockBackend
    df = pd.read_parquet(out_path)
    completions = {row["prompt"]: f"\\boxed{{{row['answer']}}}" for _, row in df.iterrows()}
    backend = MockBackend(completions=completions)
    result = run_monitor(sample_path=out_path, backend=backend, max_tokens=64)
    assert result["overall_acc"] == 1.0
    for cat, acc in result["per_category_acc"].items():
        assert acc == 1.0
