"""Tests for ahc.generators.cipher."""
from all_hard_categories_plan.ahc.generators import cipher as cipher_gen
from all_hard_categories_plan.ahc.verifiers import cipher as cipher_vf


def test_generated_row_has_required_fields():
    row = cipher_gen.generate_one(seed=42, difficulty=2)
    for k in ("id", "prompt", "answer", "category", "examples", "query"):
        assert k in row, f"missing field {k}"
    assert row["category"] == "cipher"


def test_generated_row_passes_verifier():
    row = cipher_gen.generate_one(seed=42, difficulty=2)
    assert cipher_vf.verify(
        examples=row["examples"], query=row["query"], candidate=row["answer"]
    ) is True


def test_generator_is_deterministic():
    a = cipher_gen.generate_one(seed=99, difficulty=3)
    b = cipher_gen.generate_one(seed=99, difficulty=3)
    assert a == b


def test_generate_batch_produces_n_rows():
    rows = cipher_gen.generate_batch(n=10, seed=7, difficulty_bins=(1, 2, 3))
    assert len(rows) == 10
    assert all(cipher_vf.verify(r["examples"], r["query"], r["answer"]) for r in rows)
