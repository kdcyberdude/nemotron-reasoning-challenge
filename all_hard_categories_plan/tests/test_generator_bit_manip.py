"""Tests for ahc.generators.bit_manip."""
from all_hard_categories_plan.ahc.generators import bit_manip as bm_gen
from all_hard_categories_plan.ahc.verifiers import bit_manip as bm_vf


def test_generated_row_has_required_fields():
    row = bm_gen.generate_one(seed=11, difficulty=2)
    for k in ("id", "prompt", "answer", "category", "examples", "query"):
        assert k in row
    assert row["category"] == "bit_manipulation"


def test_generated_row_passes_verifier():
    row = bm_gen.generate_one(seed=11, difficulty=2)
    assert bm_vf.verify(examples=row["examples"], query=row["query"], candidate=row["answer"]) is True


def test_generator_is_deterministic():
    a = bm_gen.generate_one(seed=33, difficulty=3)
    b = bm_gen.generate_one(seed=33, difficulty=3)
    assert a == b


def test_generate_batch():
    rows = bm_gen.generate_batch(n=8, seed=1, difficulty_bins=(1, 2))
    assert len(rows) == 8
    assert all(bm_vf.verify(r["examples"], r["query"], r["answer"]) for r in rows)
