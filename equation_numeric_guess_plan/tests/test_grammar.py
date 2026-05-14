import pytest

from eqnum.grammar import FAMILIES, evaluate, gym_families, held_out_family


def test_catalog_contains_core_families():
    for fam in ["concat", "reverse_concat", "abs_diff", "mul", "add", "sub", "digit_xor"]:
        assert fam in FAMILIES, f"missing family {fam}"


def test_evaluate_concat():
    # str-level concat preserves leading zeros
    assert evaluate("concat", "06", "67") == "0667"


def test_evaluate_concat_int():
    # int parse drops leading zero
    assert evaluate("concat_int", "06", "67") == "667"


def test_evaluate_reverse_concat():
    assert evaluate("reverse_concat", "06", "67") == "6706"


def test_evaluate_mul():
    assert evaluate("mul", "96", "54") == "5184"


def test_evaluate_abs_diff():
    assert evaluate("abs_diff", "16", "21") == "5"
    assert evaluate("abs_diff", "21", "16") == "5"


def test_evaluate_floordiv_safe_returns_none_on_zero():
    assert evaluate("floordiv_safe", "10", "0") is None


def test_evaluate_mod_safe_returns_none_on_zero():
    assert evaluate("mod_safe", "10", "0") is None


def test_evaluate_pairwise_sum():
    # Zero-padded: 06 + 67 → digits (0,6) (6,7) → (0+6)%10=6, (6+7)%10=3 → "63"
    assert evaluate("pairwise_sum", "06", "67") == "63"


def test_evaluate_pairwise_diff():
    # Zero-padded: |0-6|=6, |6-7|=1 → "61"
    assert evaluate("pairwise_diff", "06", "67") == "61"


def test_evaluate_unknown_raises():
    with pytest.raises(KeyError):
        evaluate("nonexistent_family", "1", "2")


def test_gym_families_non_empty():
    assert len(gym_families()) >= 10


def test_held_out_family_is_known():
    assert held_out_family() in FAMILIES
