"""Tests for ahc.generators.cryptarithm."""
from all_hard_categories_plan.ahc.generators import cryptarithm as gen
from all_hard_categories_plan.ahc.verifiers import cryptarithm as vf


def test_deduce_row_passes_verifier():
    row = gen.generate_one(seed=11, difficulty=2, variant="deduce")
    assert vf.verify(examples=row["examples"], query=row["query"], candidate=row["answer"]) is True
    assert row["category"] == "cryptarithm_deduce"


def test_guess_row_passes_verifier():
    row = gen.generate_one(seed=11, difficulty=2, variant="guess")
    assert vf.verify(examples=row["examples"], query=row["query"], candidate=row["answer"]) is True
    assert row["category"] == "cryptarithm_guess"


def test_generator_is_deterministic():
    a = gen.generate_one(seed=44, difficulty=3, variant="deduce")
    b = gen.generate_one(seed=44, difficulty=3, variant="deduce")
    assert a == b
