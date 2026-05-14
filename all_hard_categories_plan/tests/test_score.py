"""Tests for ahc.score."""
import math

from all_hard_categories_plan.ahc import score


def test_extract_boxed_simple():
    assert score.extract_boxed("Therefore the answer is \\boxed{42}.") == "42"


def test_extract_boxed_returns_last_when_multiple():
    text = "First guess: \\boxed{1}. Final answer: \\boxed{99}."
    assert score.extract_boxed(text) == "99"


def test_extract_boxed_handles_nested_braces():
    text = "Final: \\boxed{f(x) = {a, b}}"
    assert score.extract_boxed(text) == "f(x) = {a, b}"


def test_extract_boxed_returns_none_when_missing():
    assert score.extract_boxed("no answer here") is None


def test_compare_numeric_equal_with_tolerance():
    assert score.compare("42", "42.0000001") is True


def test_compare_numeric_not_equal():
    assert score.compare("42", "43") is False


def test_compare_string_case_insensitive_whitespace_norm():
    assert score.compare("Hello World", "  hello   world  ") is True


def test_compare_mixed_string_numeric_falls_back_to_string():
    assert score.compare("17/", "17/") is True
    assert score.compare("17/", "17") is False


def test_wilson_ci_known_values():
    # 50/100 → ~ (0.402, 0.597) at 95% (Wilson)
    lo, hi = score.wilson_ci(50, 100, z=1.96)
    assert math.isclose(lo, 0.4038, abs_tol=0.005)
    assert math.isclose(hi, 0.5962, abs_tol=0.005)


def test_wilson_ci_zero_success():
    lo, hi = score.wilson_ci(0, 50, z=1.96)
    assert lo == 0.0
    assert 0.0 < hi < 0.10


def test_score_split_returns_per_category_breakdown():
    rows = [
        {"id": "a", "category": "cipher", "answer": "cat", "model_output": "X \\boxed{cat}"},
        {"id": "b", "category": "cipher", "answer": "dog", "model_output": "X \\boxed{cat}"},
        {"id": "c", "category": "bit_manipulation", "answer": "00001111", "model_output": "X \\boxed{00001111}"},
    ]
    result = score.score_split(rows)
    assert result["overall"]["correct"] == 2
    assert result["overall"]["total"] == 3
    assert result["by_category"]["cipher"]["correct"] == 1
    assert result["by_category"]["bit_manipulation"]["correct"] == 1
