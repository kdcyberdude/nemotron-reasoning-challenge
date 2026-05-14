"""Tests for ahc.verifiers.bit_manip."""
from all_hard_categories_plan.ahc.verifiers import bit_manip


def _bin8(n: int) -> str:
    return format(n & 0xFF, "08b")


def test_verifier_accepts_simple_xor_program():
    mask = 0xAA
    examples = [(_bin8(i), _bin8(i ^ mask)) for i in [0x01, 0x10, 0xFF, 0x55]]
    query = _bin8(0x42)
    expected = _bin8(0x42 ^ mask)
    assert bit_manip.verify(examples=examples, query=query, candidate=expected) is True


def test_verifier_rejects_wrong_candidate():
    mask = 0xAA
    examples = [(_bin8(i), _bin8(i ^ mask)) for i in [0x01, 0x10, 0xFF]]
    assert bit_manip.verify(examples=examples, query=_bin8(0x42), candidate=_bin8(0x99)) is False


def test_verifier_handles_not_program():
    examples = [(_bin8(i), _bin8(~i)) for i in [0x01, 0x55, 0xAA, 0xFF]]
    expected = _bin8(~0x42)
    assert bit_manip.verify(examples=examples, query=_bin8(0x42), candidate=expected) is True


def test_verifier_returns_false_when_no_program_fits():
    # Random pairs that no shallow program can fit
    examples = [
        (_bin8(0x01), _bin8(0xCC)),
        (_bin8(0x02), _bin8(0x33)),
        (_bin8(0xFF), _bin8(0x77)),
    ]
    assert bit_manip.verify(examples=examples, query=_bin8(0x00), candidate=_bin8(0x00)) is False


def test_apply_returns_none_when_no_program_fits():
    examples = [
        (_bin8(0x01), _bin8(0xCC)),
        (_bin8(0x02), _bin8(0x33)),
    ]
    assert bit_manip.apply(examples=examples, query=_bin8(0x00)) is None
