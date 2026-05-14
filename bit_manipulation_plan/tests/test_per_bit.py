"""TDD tests for the per-bit-recipe synth generator."""
from __future__ import annotations

import random

import pytest

from bit_manipulation_plan.bitman.per_bit import (
    BitRule,
    N_BITS,
    PerBitRule,
    PerBitPuzzle,
    _bit_at,
    _eval_bit_rule,
    execute,
    generate_corpus,
    generate_puzzle,
    sample_mixed_rule,
    sample_partial_strided_rule,
    sample_strided_rule,
    truth_table,
    truth_table_hash,
)


class TestBitAt:
    def test_msb_convention(self):
        # 0b10000000 — bit 0 is the leftmost 1
        assert _bit_at(0b10000000, 0) == 1
        # 0b00000001 — bit 7 is the rightmost 1
        assert _bit_at(0b00000001, 7) == 1
        # 0b01010101 alternating
        for k in range(8):
            assert _bit_at(0b01010101, k) == (k % 2)


class TestEvalBitRule:
    def test_identity(self):
        rule = BitRule(family="I", primary=3, secondary=None)
        # Bit 3 of 0b00010000 is 1
        assert _eval_bit_rule(rule, 0b00010000) == 1
        # Bit 3 of 0b11100000 is 0
        assert _eval_bit_rule(rule, 0b11100000) == 0

    def test_not(self):
        rule = BitRule(family="NOT", primary=0, secondary=None)
        assert _eval_bit_rule(rule, 0b10000000) == 0
        assert _eval_bit_rule(rule, 0b00000000) == 1

    def test_constant_0(self):
        rule = BitRule(family="0", primary=None, secondary=None)
        for x in (0, 0xAA, 0xFF):
            assert _eval_bit_rule(rule, x) == 0

    def test_constant_1(self):
        rule = BitRule(family="1", primary=None, secondary=None)
        for x in (0, 0xAA, 0xFF):
            assert _eval_bit_rule(rule, x) == 1

    def test_xor(self):
        # 0b10100000 → bit 0 = 1, bit 2 = 1, XOR = 0
        rule = BitRule(family="XOR", primary=0, secondary=2)
        assert _eval_bit_rule(rule, 0b10100000) == 0
        # 0b10000000 → bit 0 = 1, bit 2 = 0, XOR = 1
        assert _eval_bit_rule(rule, 0b10000000) == 1

    def test_and_not(self):
        # AND-NOT: a AND (NOT b). primary=0, secondary=1.
        # 0b10000000 → bit 0 = 1, bit 1 = 0, NOT b = 1, AND = 1
        rule = BitRule(family="AND-NOT", primary=0, secondary=1)
        assert _eval_bit_rule(rule, 0b10000000) == 1
        # 0b11000000 → bit 0 = 1, bit 1 = 1, NOT b = 0, AND = 0
        assert _eval_bit_rule(rule, 0b11000000) == 0


class TestExecute:
    def test_constant_zero_rule(self):
        rule = PerBitRule(bits=tuple(
            BitRule(family="0", primary=None, secondary=None) for _ in range(N_BITS)
        ))
        for x in [0x00, 0xAA, 0xFF]:
            assert execute(rule, x) == 0x00

    def test_identity_rule(self):
        # output[k] = input[k] for all k
        rule = PerBitRule(bits=tuple(
            BitRule(family="I", primary=k, secondary=None) for k in range(N_BITS)
        ))
        for x in [0x00, 0x55, 0xAA, 0xFF, 0x12, 0xE3]:
            assert execute(rule, x) == x

    def test_strided_xor_rule(self):
        # output[k] = input[k] XOR input[(k+1) % 8]
        rule = PerBitRule(bits=tuple(
            BitRule(family="XOR", primary=k, secondary=(k + 1) % N_BITS) for k in range(N_BITS)
        ))
        # 0b10101010 XOR 0b01010101 = 0b11111111
        # Actually let me verify manually: input 0xAA = 10101010
        # primary bit k, secondary bit (k+1)%8:
        # k=0: in[0]=1, in[1]=0, XOR=1
        # k=1: in[1]=0, in[2]=1, XOR=1
        # k=2: in[2]=1, in[3]=0, XOR=1
        # ...
        # All XORs = 1, output = 0xFF
        assert execute(rule, 0xAA) == 0xFF


class TestSamplers:
    def test_strided_rule_has_uniform_family(self):
        rng = random.Random(0)
        rule = sample_strided_rule(rng)
        families = {b.family for b in rule.bits}
        assert len(families) == 1

    def test_strided_rule_increments_by_one(self):
        rng = random.Random(0)
        rule = sample_strided_rule(rng)
        primaries = [b.primary for b in rule.bits]
        # Each subsequent primary should be (prev + 1) % 8
        for i in range(1, N_BITS):
            assert primaries[i] == (primaries[i - 1] + 1) % N_BITS

    def test_mixed_rule_varies(self):
        rng = random.Random(0)
        # Several samples should show variety
        rules = [sample_mixed_rule(rng) for _ in range(10)]
        families_per_rule = [tuple(b.family for b in r.bits) for r in rules]
        # Not all rules can be identical
        assert len(set(families_per_rule)) > 1

    def test_partial_strided_has_some_constants(self):
        rng = random.Random(2)
        rule = sample_partial_strided_rule(rng)
        # Should have at least 1 constant ('1') bit somewhere
        constant_count = sum(1 for b in rule.bits if b.family in ("0", "1"))
        assert constant_count >= 1


class TestTruthTable:
    def test_length_256(self):
        rng = random.Random(0)
        rule = sample_strided_rule(rng)
        assert len(truth_table(rule)) == 256

    def test_hash_is_sha256_hex(self):
        rng = random.Random(0)
        rule = sample_strided_rule(rng)
        h = truth_table_hash(rule)
        assert len(h) == 64


class TestGeneratePuzzle:
    def test_basic(self):
        rng = random.Random(0)
        p = generate_puzzle(rng, n_demos=8)
        assert isinstance(p, PerBitPuzzle)
        assert len(p.demos) == 8
        assert 0 <= p.query_input <= 0xFF
        assert 0 <= p.query_output <= 0xFF

    def test_self_consistency(self):
        rng = random.Random(0)
        for _ in range(20):
            p = generate_puzzle(rng, n_demos=8)
            # Every demo must produce its expected output
            for inp, out in p.demos:
                assert execute(p.rule, inp) == out
            # Query consistency
            assert execute(p.rule, p.query_input) == p.query_output

    def test_query_not_in_demos(self):
        rng = random.Random(0)
        for _ in range(20):
            p = generate_puzzle(rng, n_demos=8)
            demo_inputs = {d[0] for d in p.demos}
            assert p.query_input not in demo_inputs


class TestCorpus:
    def test_dedup(self):
        rng = random.Random(7)
        corpus = generate_corpus(rng, target_n=30, n_demos=8, max_attempts=2000)
        hashes = {truth_table_hash(p.rule) for p in corpus}
        assert len(hashes) == len(corpus)

    def test_caps_at_target(self):
        rng = random.Random(8)
        corpus = generate_corpus(rng, target_n=20, n_demos=8, max_attempts=1000)
        assert 1 <= len(corpus) <= 20
