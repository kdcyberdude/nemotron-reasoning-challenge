import math

from eqnum.score import extract_boxed, score_split, wilson_ci


def test_extract_boxed_basic():
    assert extract_boxed("blah \\boxed{42} done") == "42"


def test_extract_boxed_last_wins():
    # If model writes multiple boxed answers, take the last (final answer).
    assert extract_boxed("\\boxed{1} ... \\boxed{99}") == "99"


def test_extract_boxed_missing_returns_none():
    assert extract_boxed("no box here") is None


def test_extract_boxed_with_punctuation_suffix():
    # Real outputs include trailing characters like '*' or '/'.
    assert extract_boxed("\\boxed{*53} is the answer") == "*53"
    assert extract_boxed("\\boxed{17/}") == "17/"


def test_extract_boxed_handles_empty_text():
    assert extract_boxed("") is None
    assert extract_boxed(None) is None


def test_wilson_ci_zero_correct():
    lo, hi = wilson_ci(0, 100)
    assert lo == 0.0
    assert hi < 0.05


def test_wilson_ci_all_correct():
    lo, hi = wilson_ci(100, 100)
    assert lo > 0.95
    # Wilson upper at p=1 sits just below 1.0 by construction.
    assert 0.999 < hi <= 1.0


def test_wilson_ci_half():
    lo, hi = wilson_ci(50, 100)
    assert 0.40 < lo < 0.45
    assert 0.55 < hi < 0.60


def test_wilson_ci_zero_total_returns_unit_interval():
    lo, hi = wilson_ci(0, 0)
    assert (lo, hi) == (0.0, 1.0)


def test_score_split_dict_shape():
    preds = [
        {"id": "a", "pred": "42", "gold": "42", "operator": "+"},
        {"id": "b", "pred": "10", "gold": "11", "operator": "+"},
        {"id": "c", "pred": "5", "gold": "5", "operator": "-"},
    ]
    res = score_split(preds)
    assert res["n_total"] == 3
    assert res["n_correct"] == 2
    assert math.isclose(res["accuracy"], 2 / 3, abs_tol=1e-6)
    assert "wilson_low" in res and "wilson_high" in res
    assert res["per_operator"]["+"]["n_total"] == 2
    assert res["per_operator"]["+"]["n_correct"] == 1
    assert res["per_operator"]["-"]["n_total"] == 1
    assert res["per_operator"]["-"]["n_correct"] == 1


def test_score_split_normalises_via_str_strip():
    # Whitespace and stringification handled inside score_split.
    preds = [
        {"id": "a", "pred": " 42 ", "gold": 42, "operator": "x"},
    ]
    res = score_split(preds)
    assert res["n_correct"] == 1
