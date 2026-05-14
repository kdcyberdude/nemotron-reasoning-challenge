"""TDD tests for the hash-based split logic."""
from __future__ import annotations

import pytest

from bit_manipulation_plan.bitman.splits import (
    HELD_OUT_BUCKETS,
    classify_id,
    id_hash_bucket,
    is_bit_manipulation,
)


def test_id_hash_deterministic():
    assert id_hash_bucket("abc123") == id_hash_bucket("abc123")


def test_id_hash_in_range():
    for i in range(200):
        assert 0 <= id_hash_bucket(f"id_{i:04d}") < 100


def test_classify_id_matches_bucket():
    for pid in ["abc123", "00066667", "ff", "deadbeef"]:
        bucket = id_hash_bucket(pid)
        expected = "held_out" if bucket < HELD_OUT_BUCKETS else "train_pool"
        assert classify_id(pid) == expected


def test_is_bit_manipulation_positive():
    prompt = "In Alice's Wonderland, a secret bit manipulation rule transforms 8-bit binary numbers..."
    assert is_bit_manipulation(prompt)


def test_is_bit_manipulation_negative():
    prompt = "A secret cipher transforms letters using a substitution..."
    assert not is_bit_manipulation(prompt)


def test_is_bit_manipulation_none_safe():
    assert not is_bit_manipulation(None)  # type: ignore[arg-type]
    assert not is_bit_manipulation("")
