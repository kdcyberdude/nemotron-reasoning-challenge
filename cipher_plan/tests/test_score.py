# cipher_plan/tests/test_score.py
from cipher_plan.eval.score import (
    extract_boxed,
    score_predictions,
    wilson_ci_lower,
)


def test_extract_boxed_simple():
    assert extract_boxed(r"\boxed{cat imagines book}") == "cat imagines book"


def test_extract_boxed_with_text_around():
    assert (
        extract_boxed(r"Step 1: think... Final answer: \boxed{the wise bird reads}")
        == "the wise bird reads"
    )


def test_extract_boxed_nested_braces_not_supported_returns_outer_balanced():
    # Plain expectation: \boxed{...} with NO nested braces.
    assert extract_boxed(r"\boxed{abc}") == "abc"


def test_extract_boxed_missing_falls_back_to_last_quoted_phrase():
    # No \boxed → fall back to last "quoted" text on its own line.
    text = 'My answer is "cat imagines book"'
    assert extract_boxed(text) == "cat imagines book"


def test_extract_boxed_none_returns_none():
    assert extract_boxed("no answer here") is None


def test_score_predictions_all_correct():
    preds = [
        {"id": "a", "prediction": r"\boxed{cat}", "answer": "cat"},
        {"id": "b", "prediction": r"\boxed{dog}", "answer": "dog"},
    ]
    r = score_predictions(preds)
    assert r["n"] == 2 and r["n_correct"] == 2 and r["accuracy"] == 1.0


def test_score_predictions_mixed():
    preds = [
        {"id": "a", "prediction": r"\boxed{cat}", "answer": "cat"},
        {"id": "b", "prediction": r"\boxed{wrong}", "answer": "dog"},
    ]
    r = score_predictions(preds)
    assert r["n"] == 2 and r["n_correct"] == 1 and r["accuracy"] == 0.5
    assert "wilson_lower" in r and 0.0 <= r["wilson_lower"] <= 0.5


def test_wilson_lower_bound_monotone():
    # More correct -> higher lower bound at same n
    assert wilson_ci_lower(70, 100) < wilson_ci_lower(90, 100)


def test_score_refuses_overlap_with_training():
    preds = [{"id": "shared", "prediction": r"\boxed{x}", "answer": "x"}]
    train_ids = {"shared"}
    import pytest
    with pytest.raises(AssertionError):
        score_predictions(preds, training_ids=train_ids)
