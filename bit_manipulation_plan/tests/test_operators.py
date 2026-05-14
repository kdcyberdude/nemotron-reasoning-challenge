"""TDD tests for the 8-bit operator library."""
from __future__ import annotations

import pytest

from bit_manipulation_plan.bitman import operators as op


class TestShifts:
    def test_shl_basic(self):
        assert op.shl(0b00000001, 1) == 0b00000010
        assert op.shl(0b10000000, 1) == 0  # MSB shifts out

    def test_shl_full(self):
        assert op.shl(0xFF, 4) == 0xF0

    def test_shr_basic(self):
        assert op.shr(0b00000010, 1) == 0b00000001
        assert op.shr(0b00000001, 1) == 0

    def test_shr_full(self):
        assert op.shr(0xFF, 4) == 0x0F


class TestRotates:
    def test_rol_basic(self):
        assert op.rol(0b10000000, 1) == 0b00000001
        assert op.rol(0b00000001, 1) == 0b00000010

    def test_rol_8_is_identity(self):
        for x in [0x00, 0xAA, 0x55, 0xFF]:
            assert op.rol(x, 8) == x

    def test_ror_basic(self):
        assert op.ror(0b00000001, 1) == 0b10000000
        assert op.ror(0b10000000, 1) == 0b01000000

    def test_ror_8_is_identity(self):
        for x in [0x00, 0xAA, 0x55, 0xFF]:
            assert op.ror(x, 8) == x

    def test_rol_ror_inverse(self):
        for x in range(256):
            for n in range(1, 8):
                assert op.rol(op.ror(x, n), n) == x


class TestBitwise:
    def test_xor(self):
        assert op.xor(0xAA, 0x55) == 0xFF
        assert op.xor(0xFF, 0xFF) == 0x00

    def test_and(self):
        assert op.and_(0xAA, 0x55) == 0x00
        assert op.and_(0xFF, 0xAA) == 0xAA

    def test_or(self):
        assert op.or_(0xAA, 0x55) == 0xFF
        assert op.or_(0x00, 0xAA) == 0xAA

    def test_not(self):
        assert op.not_(0x00) == 0xFF
        assert op.not_(0xAA) == 0x55
        assert op.not_(0xFF) == 0x00


class TestTernary:
    def test_maj_all_zero(self):
        assert op.maj(0, 0, 0) == 0

    def test_maj_all_one(self):
        assert op.maj(0xFF, 0xFF, 0xFF) == 0xFF

    def test_maj_two_of_three(self):
        # bit 0: maj(1,1,0)=1; bit 1: maj(0,0,1)=0
        assert op.maj(0b01, 0b01, 0b10) == 0b01

    def test_choose_all_true(self):
        # choose(c, a, b) = (c & a) | (~c & b)
        # c=1 → pick a
        assert op.choose(0xFF, 0xAA, 0x55) == 0xAA

    def test_choose_all_false(self):
        # c=0 → pick b
        assert op.choose(0x00, 0xAA, 0x55) == 0x55

    def test_choose_mixed(self):
        # bit0 c=1→a, bit1 c=0→b
        # c=0b01, a=0b11, b=0b10 → bit0=1, bit1=1 → 0b11
        assert op.choose(0b01, 0b11, 0b10) == 0b11


class TestMask:
    def test_mask_is_and(self):
        for x in [0x00, 0xAA, 0xFF]:
            for m in [0x0F, 0xF0, 0x33]:
                assert op.mask(x, m) == op.and_(x, m)


class TestAllOpsRespect8Bit:
    """Every op must return a value in [0, 255]."""

    def test_unary_no_op_exceeds_8bit(self):
        for x in range(256):
            assert 0 <= op.not_(x) <= 0xFF
            for n in range(0, 9):
                assert 0 <= op.shl(x, n) <= 0xFF
                assert 0 <= op.shr(x, n) <= 0xFF
                assert 0 <= op.rol(x, n) <= 0xFF
                assert 0 <= op.ror(x, n) <= 0xFF

    def test_binary_no_op_exceeds_8bit(self):
        # Sample to keep test fast; correctness already covered by unit tests
        for x in [0x00, 0x33, 0xAA, 0xFF]:
            for y in [0x00, 0x33, 0xAA, 0xFF]:
                assert 0 <= op.xor(x, y) <= 0xFF
                assert 0 <= op.and_(x, y) <= 0xFF
                assert 0 <= op.or_(x, y) <= 0xFF


class TestOpTable:
    def test_op_table_has_all_ops(self):
        expected = {"shl", "shr", "rol", "ror", "not", "xor", "and", "or", "maj", "choose", "mask"}
        assert set(op.OP_TABLE.keys()) == expected

    def test_op_table_arities(self):
        for name in ("shl", "shr", "rol", "ror", "not"):
            assert op.OP_TABLE[name]["arity"] == 1
        for name in ("xor", "and", "or"):
            assert op.OP_TABLE[name]["arity"] == 2
        for name in ("maj", "choose"):
            assert op.OP_TABLE[name]["arity"] == 3
