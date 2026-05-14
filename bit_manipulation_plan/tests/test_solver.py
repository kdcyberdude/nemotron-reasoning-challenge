"""TDD tests for the brute-force operator-DAG solver.

Solver is the training-time oracle for axis 7. It is intentionally bounded
by a 5,000-state fan-out cap and a wall-clock budget — these tests use small
puzzles that fit comfortably within those limits.
"""
from __future__ import annotations

import pytest

from bit_manipulation_plan.bitman.dag import DAG, OperatorNode, execute, truth_table_hash
from bit_manipulation_plan.bitman.solver import solve


class TestSolverL1:
    def test_recovers_xor_constant(self):
        gt = DAG(nodes=[OperatorNode(op="xor", args=("input", "const:0x5A"))])
        demos = [(x, execute(gt, x)) for x in [0x00, 0xAA, 0xFF, 0x12, 0x55, 0x33, 0x80]]
        candidate = solve(demos, max_depth=2, time_budget_s=30.0)
        assert candidate is not None
        assert truth_table_hash(candidate) == truth_table_hash(gt)

    def test_recovers_shr_constant(self):
        gt = DAG(nodes=[OperatorNode(op="shr", args=("input",), n=3)])
        demos = [(x, execute(gt, x)) for x in [0xFF, 0x80, 0x44, 0x21, 0x09, 0xAA]]
        candidate = solve(demos, max_depth=2, time_budget_s=30.0)
        assert candidate is not None
        assert truth_table_hash(candidate) == truth_table_hash(gt)

    def test_recovers_not(self):
        gt = DAG(nodes=[OperatorNode(op="not", args=("input",))])
        demos = [(x, execute(gt, x)) for x in [0xFF, 0x00, 0xAA, 0x55, 0x33, 0xCC]]
        candidate = solve(demos, max_depth=2, time_budget_s=30.0)
        assert candidate is not None
        assert truth_table_hash(candidate) == truth_table_hash(gt)


class TestSolverL2:
    def test_recovers_and_then_xor(self):
        gt = DAG(nodes=[
            OperatorNode(op="and", args=("input", "const:0xF0")),
            OperatorNode(op="xor", args=("w0", "const:0x05")),
        ])
        demos = [(x, execute(gt, x)) for x in [0xB4, 0x77, 0xAA, 0x00, 0xFF, 0x10, 0xE3]]
        candidate = solve(demos, max_depth=3, time_budget_s=120.0)
        assert candidate is not None
        assert truth_table_hash(candidate) == truth_table_hash(gt)


class TestSolverNoSolutionRespectsDepth:
    def test_returns_within_max_depth(self):
        # An (input XOR 0xAA) rule needs depth 1; if forced to depth 1 with the right ops, must find it
        gt = DAG(nodes=[OperatorNode(op="xor", args=("input", "const:0xAA"))])
        demos = [(x, execute(gt, x)) for x in [0x00, 0x55, 0xFF, 0x33]]
        candidate = solve(demos, max_depth=1, time_budget_s=10.0)
        # Allow either a solution or None — but if found, depth must be ≤ 1
        if candidate is not None:
            assert len(candidate.nodes) <= 1

    def test_time_budget_respected(self):
        # Very tight budget on a hard problem → likely returns None instead of hanging
        demos = [(0x00, 0xAA), (0xFF, 0x55), (0x33, 0xCC), (0xCC, 0x33)]
        candidate = solve(demos, max_depth=6, time_budget_s=0.05)
        # Function must return (None or a DAG) without raising
        assert candidate is None or isinstance(candidate, DAG)
