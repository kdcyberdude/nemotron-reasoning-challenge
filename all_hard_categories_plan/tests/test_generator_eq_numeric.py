"""Tests for ahc.generators.eq_numeric."""
from all_hard_categories_plan.ahc.generators import eq_numeric as gen
from all_hard_categories_plan.ahc.verifiers import eq_numeric as vf


def test_deduce_row_passes_verifier():
    row = gen.generate_one(seed=5, difficulty=2, variant="deduce")
    assert vf.verify(examples=row["examples"], query=row["query"], candidate=row["answer"]) is True
    assert row["category"] == "equation_numeric_deduce"


def test_guess_row_passes_verifier():
    row = gen.generate_one(seed=5, difficulty=2, variant="guess")
    assert vf.verify(examples=row["examples"], query=row["query"], candidate=row["answer"]) is True
    assert row["category"] == "equation_numeric_guess"


def test_generator_is_deterministic():
    a = gen.generate_one(seed=77, difficulty=3, variant="deduce")
    b = gen.generate_one(seed=77, difficulty=3, variant="deduce")
    assert a == b


def test_generate_batch_balanced():
    rows = gen.generate_batch(n=10, seed=1, variant="deduce", difficulty_bins=(1, 2, 3))
    assert len(rows) == 10
    assert all(vf.verify(r["examples"], r["query"], r["answer"]) for r in rows)
