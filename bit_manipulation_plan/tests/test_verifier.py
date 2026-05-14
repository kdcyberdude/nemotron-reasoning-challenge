"""TDD tests for the verifier — DAG execution against demo pairs + parse/format helpers."""
from __future__ import annotations

import pytest

from bit_manipulation_plan.bitman.dag import DAG, OperatorNode
from bit_manipulation_plan.bitman.verifier import (
    VerifyResult,
    binary_match,
    format_binary,
    parse_binary,
    verify_against_demos,
)


class TestParseBinary:
    def test_basic(self):
        assert parse_binary("01010001") == 0x51
        assert parse_binary("11111111") == 0xFF
        assert parse_binary("00000000") == 0x00

    def test_strips_whitespace(self):
        assert parse_binary("  01010001  ") == 0x51

    def test_rejects_bad_length(self):
        with pytest.raises(AssertionError):
            parse_binary("0101")

    def test_rejects_bad_chars(self):
        with pytest.raises(AssertionError):
            parse_binary("0101000x")


class TestFormatBinary:
    def test_basic(self):
        assert format_binary(0x51) == "01010001"
        assert format_binary(0xFF) == "11111111"
        assert format_binary(0x00) == "00000000"

    def test_masks_to_8bit(self):
        # Values > 0xFF get masked
        assert format_binary(0x151) == "01010001"

    def test_roundtrip_all_256(self):
        for x in range(256):
            assert parse_binary(format_binary(x)) == x


class TestBinaryMatch:
    def test_match(self):
        assert binary_match("01010001", 0x51) is True

    def test_no_match(self):
        assert binary_match("01010001", 0x52) is False


class TestVerifyAgainstDemos:
    def test_correct_dag_passes(self):
        dag = DAG(nodes=[OperatorNode(op="xor", args=("input", "const:0x5A"))])
        demos = [(x, x ^ 0x5A) for x in [0x00, 0xAA, 0xFF, 0x12]]
        result = verify_against_demos(dag, demos)
        assert isinstance(result, VerifyResult)
        assert result.all_correct is True
        assert result.errors == 0
        assert result.first_failure is None

    def test_wrong_dag_fails(self):
        # actual rule: y = x XOR 0x5A; tested DAG: y = x XOR 0x33
        dag = DAG(nodes=[OperatorNode(op="xor", args=("input", "const:0x33"))])
        demos = [(0xAA, 0xAA ^ 0x5A)]
        result = verify_against_demos(dag, demos)
        assert result.all_correct is False
        assert result.first_failure == 0
        assert result.errors == 1

    def test_partial_match_reports_first_failure(self):
        # XOR 0x5A is correct for demos 0..1 but wrong for demo 2
        dag = DAG(nodes=[OperatorNode(op="xor", args=("input", "const:0x5A"))])
        # First two pairs are correct; third deliberately wrong
        demos = [
            (0x00, 0x5A),
            (0xAA, 0xF0),
            (0x12, 0x00),  # actual would be 0x12 ^ 0x5A = 0x48, but we say 0x00
        ]
        result = verify_against_demos(dag, demos)
        assert result.all_correct is False
        assert result.errors == 1
        assert result.first_failure == 2

    def test_empty_demos(self):
        dag = DAG(nodes=[OperatorNode(op="xor", args=("input", "const:0x5A"))])
        result = verify_against_demos(dag, [])
        assert result.all_correct is True
        assert result.errors == 0
        assert result.first_failure is None
