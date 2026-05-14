"""TDD tests for the synthetic puzzle generator."""
from __future__ import annotations

import random

import pytest

from bit_manipulation_plan.bitman.dag import truth_table_hash
from bit_manipulation_plan.bitman.synth import Puzzle, generate_corpus, generate_puzzle
from bit_manipulation_plan.bitman.verifier import verify_against_demos


def test_generate_puzzle_l1():
    rng = random.Random(0)
    p = generate_puzzle(tier="L1", n_demos=6, rng=rng)
    assert isinstance(p, Puzzle)
    assert p.dag is not None
    assert len(p.demos) == 6
    assert 0 <= p.query_input <= 0xFF
    assert 0 <= p.query_output <= 0xFF


def test_generated_puzzle_self_consistent():
    rng = random.Random(0)
    for _ in range(20):
        p = generate_puzzle(tier="L2", n_demos=6, rng=rng)
        result = verify_against_demos(p.dag, p.demos)
        assert result.all_correct
        # Query consistency too
        from bit_manipulation_plan.bitman.dag import execute
        assert execute(p.dag, p.query_input) == p.query_output


def test_query_input_not_in_demos():
    rng = random.Random(0)
    for _ in range(20):
        p = generate_puzzle(tier="L2", n_demos=6, rng=rng)
        demo_inputs = {d[0] for d in p.demos}
        assert p.query_input not in demo_inputs


def test_corpus_dedupe_by_tt_hash():
    rng = random.Random(1)
    corpus = generate_corpus(tier="L1", target_n=20, n_demos=6, rng=rng, max_attempts=500)
    hashes = {truth_table_hash(p.dag) for p in corpus}
    assert len(hashes) == len(corpus)


def test_corpus_caps_at_target_or_max_attempts():
    rng = random.Random(2)
    corpus = generate_corpus(tier="L2", target_n=30, n_demos=6, rng=rng, max_attempts=1000)
    assert 1 <= len(corpus) <= 30


def test_l4_tier_generates_deep_dags():
    rng = random.Random(3)
    p = generate_puzzle(tier="L4", n_demos=8, rng=rng)
    assert 7 <= len(p.dag.nodes) <= 10
