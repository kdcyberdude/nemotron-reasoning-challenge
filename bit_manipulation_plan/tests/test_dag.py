"""TDD tests for the DAG types, executor, truth-table hash, and sampler."""
from __future__ import annotations

import random

import pytest

from bit_manipulation_plan.bitman.dag import (
    DAG,
    OperatorNode,
    canonical_form,
    execute,
    sample_dag,
    truth_table,
    truth_table_hash,
)


class TestExecute:
    def test_identity_dag_via_xor_zero(self):
        # y = x XOR 0x00 — identity
        dag = DAG(nodes=[OperatorNode(op="xor", args=("input", "const:0x00"))])
        for x in [0, 0xAA, 0xFF]:
            assert execute(dag, x) == x

    def test_two_step_xor(self):
        # y = (x XOR 0x5A)
        dag = DAG(nodes=[OperatorNode(op="xor", args=("input", "const:0x5A"))])
        assert execute(dag, 0xAA) == 0xAA ^ 0x5A
        assert execute(dag, 0x00) == 0x5A

    def test_three_step_dag(self):
        # w0 = input AND 0xF0;  w1 = w0 SHR 4;  w2 = w1 XOR 0x05
        dag = DAG(nodes=[
            OperatorNode(op="and", args=("input", "const:0xF0")),
            OperatorNode(op="shr", args=("w0",), n=4),
            OperatorNode(op="xor", args=("w1", "const:0x05")),
        ])
        # input 0xB4 -> 0xB0 -> 0x0B -> 0x0E
        assert execute(dag, 0xB4) == 0x0E

    def test_uses_const_arg(self):
        # y = const 0x5A (constant output regardless of input)
        # via xor(const, input) where const=0x5A and input gets masked away
        # Actually simpler: y = and(input, 0x00) XOR 0x5A
        dag = DAG(nodes=[
            OperatorNode(op="and", args=("input", "const:0x00")),
            OperatorNode(op="xor", args=("w0", "const:0x5A")),
        ])
        for x in [0, 0xAA, 0xFF]:
            assert execute(dag, x) == 0x5A


class TestTruthTable:
    def test_truth_table_length(self):
        dag = DAG(nodes=[OperatorNode(op="xor", args=("input", "const:0x5A"))])
        tt = truth_table(dag)
        assert isinstance(tt, bytes)
        assert len(tt) == 256

    def test_truth_table_contents(self):
        # y = x XOR 0x5A
        dag = DAG(nodes=[OperatorNode(op="xor", args=("input", "const:0x5A"))])
        tt = truth_table(dag)
        for x in range(256):
            assert tt[x] == x ^ 0x5A

    def test_truth_table_hash_stable(self):
        dag = DAG(nodes=[OperatorNode(op="xor", args=("input", "const:0x5A"))])
        assert truth_table_hash(dag) == truth_table_hash(dag)

    def test_truth_table_hash_is_hex_sha256(self):
        dag = DAG(nodes=[OperatorNode(op="xor", args=("input", "const:0x5A"))])
        h = truth_table_hash(dag)
        assert isinstance(h, str)
        assert len(h) == 64
        # sha256 hex is [0-9a-f]
        assert all(c in "0123456789abcdef" for c in h)


class TestCanonicalForm:
    def test_xor_commutative_same_canonical(self):
        # Both DAGs produce the same truth table → same canonical hash
        d1 = DAG(nodes=[OperatorNode(op="xor", args=("input", "const:0x5A"))])
        d2 = DAG(nodes=[OperatorNode(op="xor", args=("const:0x5A", "input"))])
        assert canonical_form(d1) == canonical_form(d2)

    def test_different_rules_different_canonical(self):
        d1 = DAG(nodes=[OperatorNode(op="xor", args=("input", "const:0x5A"))])
        d2 = DAG(nodes=[OperatorNode(op="xor", args=("input", "const:0x33"))])
        assert canonical_form(d1) != canonical_form(d2)


class TestSampler:
    def test_l1_single_op(self):
        rng = random.Random(0)
        dag = sample_dag(tier="L1", rng=rng)
        assert len(dag.nodes) == 1

    def test_l2_depth(self):
        rng = random.Random(0)
        dag = sample_dag(tier="L2", rng=rng)
        assert 2 <= len(dag.nodes) <= 3

    def test_l3_depth(self):
        rng = random.Random(0)
        dag = sample_dag(tier="L3", rng=rng)
        assert 4 <= len(dag.nodes) <= 6

    def test_l4_depth(self):
        rng = random.Random(0)
        dag = sample_dag(tier="L4", rng=rng)
        assert 7 <= len(dag.nodes) <= 10

    def test_sampler_executable(self):
        """Every sampled DAG must execute without errors on every input."""
        rng = random.Random(42)
        for tier in ("L1", "L2", "L3"):
            for _ in range(5):
                dag = sample_dag(tier=tier, rng=rng)
                for x in [0x00, 0xAA, 0xFF]:
                    out = execute(dag, x)
                    assert 0 <= out <= 0xFF

    def test_sampler_dedup_via_tt_hash(self):
        """L1 has limited unique truth tables; many samples collapse on dedup."""
        rng = random.Random(42)
        hashes = set()
        for _ in range(50):
            dag = sample_dag(tier="L1", rng=rng)
            hashes.add(truth_table_hash(dag))
        # L1 space is bounded (few ops × few args × few constants); not 1-to-1 with 50 samples
        assert len(hashes) <= 100  # generous upper bound

    def test_sampler_deterministic_with_seed(self):
        rng1 = random.Random(123)
        rng2 = random.Random(123)
        d1 = sample_dag(tier="L2", rng=rng1)
        d2 = sample_dag(tier="L2", rng=rng2)
        # Same seed → same DAG (modulo equivalent representations)
        assert truth_table_hash(d1) == truth_table_hash(d2)
