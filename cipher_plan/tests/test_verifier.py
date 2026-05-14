# cipher_plan/tests/test_verifier.py
from cipher_plan.data.verifier import apply_substitution, build_substitution, verify


def test_identity_substitution_roundtrip():
    sigma = {c: c for c in "abcdefghijklmnopqrstuvwxyz"}
    assert apply_substitution("the dragon", sigma) == "the dragon"


def test_simple_substitution():
    sigma = {"a": "x", "b": "y"}
    assert apply_substitution("ab", sigma) == "xy"


def test_spaces_preserved():
    sigma = {"a": "z", "b": "y", "c": "x"}
    assert apply_substitution("a bc", sigma) == "z yx"


def test_verify_correct():
    sigma = {c: c for c in "abcdefghijklmnopqrstuvwxyz"}
    sigma["c"] = "p"
    sigma["a"] = "w"
    sigma["t"] = "b"
    # apply σ to plain "cat" yields cipher "pwb"; verify reverses it
    assert verify("pwb", sigma, "cat") is True


def test_verify_incorrect():
    sigma = {c: c for c in "abcdefghijklmnopqrstuvwxyz"}
    sigma["c"] = "p"
    assert verify("pwb", sigma, "wrong") is False


def test_build_substitution_is_bijection():
    sigma = build_substitution(seed=42)
    assert len(set(sigma.values())) == 26
    assert set(sigma.keys()) == set("abcdefghijklmnopqrstuvwxyz")
    assert set(sigma.values()) == set("abcdefghijklmnopqrstuvwxyz")
