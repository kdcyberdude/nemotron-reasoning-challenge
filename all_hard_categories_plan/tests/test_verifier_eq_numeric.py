"""Tests for ahc.verifiers.eq_numeric."""
from all_hard_categories_plan.ahc.verifiers import eq_numeric


def test_verifier_accepts_concat_op():
    # '|' rule = a concat b
    examples = [("12|34", "1234"), ("99|01", "9901")]
    assert eq_numeric.verify(examples=examples, query="56|78", candidate="5678") is True


def test_verifier_rejects_wrong_for_concat():
    examples = [("12|34", "1234"), ("99|01", "9901")]
    assert eq_numeric.verify(examples=examples, query="56|78", candidate="9999") is False


def test_verifier_handles_mixed_operators():
    # '|' = concat, '+' = a+b
    examples = [("12|34", "1234"), ("99|01", "9901"), ("10+20", "30"), ("5+5", "10")]
    assert eq_numeric.verify(examples=examples, query="3+4", candidate="7") is True


def test_verifier_guess_falls_back_to_absdiff():
    # Examples only define '+'; query uses unseen '?'
    examples = [("10+20", "30")]
    assert eq_numeric.verify(examples=examples, query="50?20", candidate="30") is True


def test_verifier_rejects_when_no_rule_fits():
    examples = [("12|34", "999"), ("13|45", "1"), ("19|02", "100")]  # no rule fits
    assert eq_numeric.verify(examples=examples, query="56|78", candidate="anything") is False
