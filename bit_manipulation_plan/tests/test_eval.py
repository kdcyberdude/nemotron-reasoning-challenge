"""TDD tests for eval harness — boxed extraction + Wilson CI scoring."""
from __future__ import annotations

import pytest

from bit_manipulation_plan.bitman.eval import (
    Prediction,
    extract_boxed_answer,
    score_predictions,
)


class TestExtractBoxedAnswer:
    def test_basic(self):
        s = "Some reasoning. \\boxed{01010001}"
        assert extract_boxed_answer(s) == "01010001"

    def test_with_whitespace(self):
        s = "blah \\boxed{ 01010001 }"
        assert extract_boxed_answer(s) == "01010001"

    def test_no_box_returns_none(self):
        assert extract_boxed_answer("no answer here") is None

    def test_empty_string(self):
        assert extract_boxed_answer("") is None

    def test_none_input_returns_none(self):
        assert extract_boxed_answer(None) is None  # type: ignore[arg-type]

    def test_multiple_boxes_takes_last(self):
        s = "First try \\boxed{11111111}. After verifying: \\boxed{00001111}"
        assert extract_boxed_answer(s) == "00001111"

    def test_rejects_non_binary(self):
        # "abc12345" is not 8-bit binary
        s = "\\boxed{abc12345}"
        assert extract_boxed_answer(s) is None

    def test_rejects_wrong_length(self):
        s = "\\boxed{0101}"
        assert extract_boxed_answer(s) is None


class TestScorePredictions:
    def test_perfect(self):
        preds = [
            Prediction(id="1", answer="01010001", prediction="01010001"),
            Prediction(id="2", answer="11110000", prediction="11110000"),
        ]
        r = score_predictions(preds)
        assert r["n_total"] == 2
        assert r["n_correct"] == 2
        assert r["accuracy"] == 1.0

    def test_half(self):
        preds = [
            Prediction(id="1", answer="01010001", prediction="01010001"),
            Prediction(id="2", answer="11110000", prediction="00000000"),
        ]
        r = score_predictions(preds)
        assert r["accuracy"] == 0.5
        assert r["wilson_lower"] < r["accuracy"] < r["wilson_upper"]

    def test_zero(self):
        preds = [
            Prediction(id="1", answer="01010001", prediction="11111111"),
        ]
        r = score_predictions(preds)
        assert r["accuracy"] == 0.0
        assert r["wilson_lower"] == 0.0

    def test_empty(self):
        r = score_predictions([])
        assert r["n_total"] == 0
        assert r["n_correct"] == 0
        assert r["accuracy"] == 0.0

    def test_wilson_lower_below_point_estimate(self):
        preds = [Prediction(id=str(i), answer="00000000", prediction="00000000" if i < 9 else "11111111") for i in range(10)]
        r = score_predictions(preds)
        assert r["accuracy"] == 0.9
        assert r["wilson_lower"] < 0.9 < r["wilson_upper"]
