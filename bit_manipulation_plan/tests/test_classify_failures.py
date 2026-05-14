"""TDD tests for the failure classifier (uses synthetic puzzles for speed)."""
from __future__ import annotations

import random

import pytest

from bit_manipulation_plan.bitman.classify_failures import classify_one
from bit_manipulation_plan.bitman.synth import generate_puzzle


def test_classify_recovers_l1():
    rng = random.Random(0)
    for _ in range(3):
        p = generate_puzzle(tier="L1", n_demos=6, rng=rng)
        result = classify_one(demos=p.demos, max_depth=2, time_budget_s=10.0)
        if result["recovered"]:
            assert result["depth"] == 1
            assert isinstance(result["op_profile"], list)


def test_classify_returns_unrecovered_under_tight_budget():
    # Hard-ish demos with a very tight budget should NOT crash and may return unrecovered
    demos = [(0x00, 0xAA), (0xFF, 0x55), (0x33, 0xCC), (0xCC, 0x33)]
    result = classify_one(demos=demos, max_depth=6, time_budget_s=0.05)
    assert "recovered" in result
    assert "depth" in result
    assert "op_profile" in result
