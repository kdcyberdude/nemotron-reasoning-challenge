"""Tests for ahc.profile_corpus."""
from pathlib import Path
import pandas as pd

from all_hard_categories_plan.ahc.profile_corpus import _percentile


def test_percentile_basic():
    xs = list(range(1, 101))  # 1..100
    assert _percentile(xs, 50) == 50
    assert _percentile(xs, 99) >= 99
    assert _percentile(xs, 0) == 1
    assert _percentile(xs, 100) == 100


def test_percentile_empty():
    assert _percentile([], 50) == 0


def test_percentile_single():
    assert _percentile([42], 50) == 42
    assert _percentile([42], 99) == 42
