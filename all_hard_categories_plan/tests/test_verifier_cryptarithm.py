"""Tests for ahc.verifiers.cryptarithm."""
from all_hard_categories_plan.ahc.verifiers import cryptarithm


def test_verifier_accepts_simple_concat_with_bijection():
    # bijection: a=1 b=2 c=3 d=4 e=5 ; rule: concat_ab
    examples = [("ab|cd", "abcd"), ("ba|aa", "baaa")]
    assert cryptarithm.verify(examples=examples, query="ce|bb", candidate="cebb") is True


def test_verifier_rejects_wrong_candidate():
    examples = [("ab|cd", "abcd"), ("ba|aa", "baaa")]
    assert cryptarithm.verify(examples=examples, query="ce|bb", candidate="zzzz") is False


def test_verifier_handles_guess_with_default_rule():
    # Examples only have '|' = concat; query uses '?' (unseen) → default abs-diff via decoded ints
    examples = [("ab|cd", "abcd")]
    # In decoded ints: a=1, b=2, c=3, d=4 → ab=12, cd=34. Query ab?cd → abs(12-34)=22 → re-encode to bb
    assert cryptarithm.verify(examples=examples, query="ab?cd", candidate="bb") is True


def test_verifier_returns_false_when_no_bijection_fits():
    examples = [("ab|cd", "999")]  # impossible to fit
    assert cryptarithm.verify(examples=examples, query="ab|cd", candidate="anything") is False
