"""TDD tests for the five CoT trace formatters (axis 2 variants)."""
from __future__ import annotations

import random

import pytest

from bit_manipulation_plan.bitman.synth import generate_puzzle
from bit_manipulation_plan.bitman.trace import (
    VARIANTS,
    format_demo_by_demo,
    format_hex_binary_dual,
    format_pseudo_python,
    format_step_labeled,
    format_truth_table_first,
)
from bit_manipulation_plan.bitman.verifier import format_binary


@pytest.fixture
def puzzle():
    rng = random.Random(0)
    return generate_puzzle(tier="L2", n_demos=6, rng=rng)


def test_variants_registry():
    expected = {
        "step_labeled",
        "truth_table_first",
        "demo_by_demo",
        "hex_binary_dual",
        "pseudo_python",
    }
    assert set(VARIANTS.keys()) == expected
    for fn in VARIANTS.values():
        assert callable(fn)


def test_step_labeled_contains_steps_and_answer(puzzle):
    s = format_step_labeled(puzzle)
    assert "Step 1:" in s
    assert "\\boxed{" in s
    assert format_binary(puzzle.query_output) in s


def test_truth_table_first_contains_demos(puzzle):
    s = format_truth_table_first(puzzle)
    for inp, out in puzzle.demos:
        assert format_binary(inp) in s
        assert format_binary(out) in s
    assert "\\boxed{" in s


def test_demo_by_demo_verifies_each(puzzle):
    s = format_demo_by_demo(puzzle)
    # Should mention each demo at least once for verification
    assert s.count("Verify against demo") >= len(puzzle.demos)
    assert "\\boxed{" in s


def test_hex_binary_dual_has_both_representations(puzzle):
    s = format_hex_binary_dual(puzzle)
    assert "0b" in s and "0x" in s
    assert "\\boxed{" in s


def test_pseudo_python_has_expression(puzzle):
    s = format_pseudo_python(puzzle)
    assert ("y =" in s) or ("rule:" in s)
    assert "\\boxed{" in s


def test_all_variants_end_with_correct_boxed_answer(puzzle):
    expected_box = f"\\boxed{{{format_binary(puzzle.query_output)}}}"
    for name, fn in VARIANTS.items():
        s = fn(puzzle)
        assert expected_box in s, f"{name} missing {expected_box}"
