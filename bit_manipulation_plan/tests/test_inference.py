"""Unit tests for inference helpers — focused on majority_vote since vLLM
itself is GPU-only and tested as an integration smoke (JOB-000)."""
from __future__ import annotations

import pytest

from bit_manipulation_plan.inference.run_inference import majority_vote


def test_clear_majority():
    samples = ["01010001", "01010001", "01010001", "11110000"]
    assert majority_vote(samples) == "01010001"


def test_tie_keeps_first():
    samples = ["01010001", "11110000"]
    assert majority_vote(samples) == "01010001"


def test_skip_none():
    samples = ["01010001", None, None, "01010001"]
    assert majority_vote(samples) == "01010001"


def test_all_none_returns_none():
    assert majority_vote([None, None]) is None


def test_empty_returns_none():
    assert majority_vote([]) is None
