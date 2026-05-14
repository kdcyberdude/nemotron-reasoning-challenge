import json
from pathlib import Path

from eqnum.grammar import FAMILIES
from eqnum.synth import generate_corpus, sample_puzzle


def test_sample_puzzle_deduce_round_trips():
    puzzle = sample_puzzle(
        seed=42, mode="deduce", k_examples=3,
        operator_symbol="+", operator_family="concat",
    )
    assert puzzle["subtype"] == "deduce"
    assert puzzle["probe_operator"] == "+"
    # Probe operator appears in examples (deduce)
    assert "+" in [e["operator"] for e in puzzle["examples"]]
    # Answer is deterministically reproducible
    a, b = puzzle["probe_operands"]
    assert puzzle["answer"] == FAMILIES["concat"].apply(a, b)


def test_sample_puzzle_guess_uses_unseen_symbol():
    puzzle = sample_puzzle(
        seed=7, mode="guess", k_examples=3,
        operator_symbol="@", operator_family="reverse_concat",
        seen_symbol_pool=["+", "-", "*"],
    )
    assert puzzle["subtype"] == "guess"
    assert puzzle["probe_operator"] == "@"
    for ex in puzzle["examples"]:
        assert ex["operator"] in ["+", "-", "*"]
        assert ex["operator"] != "@"


def test_sample_puzzle_prompt_has_wonderland_frame():
    puzzle = sample_puzzle(
        seed=1, mode="deduce", k_examples=3,
        operator_symbol="+", operator_family="abs_diff",
    )
    assert "In Alice's Wonderland" in puzzle["prompt"]
    assert "Now, determine the result for:" in puzzle["prompt"]


def test_sample_puzzle_invalid_family_raises():
    import pytest

    with pytest.raises(ValueError):
        sample_puzzle(
            seed=1, mode="deduce", k_examples=3,
            operator_symbol="+", operator_family="nonexistent_family",
        )


def test_sample_puzzle_invalid_mode_raises():
    import pytest

    with pytest.raises(ValueError):
        sample_puzzle(
            seed=1, mode="invalid_mode", k_examples=3,
            operator_symbol="+", operator_family="add",
        )


def test_generate_corpus_writes_jsonl(tmp_path):
    out = tmp_path / "corpus.jsonl"
    stats = generate_corpus(n=20, out_path=str(out), seed=0)
    assert stats["n_written"] >= 18   # allow a few failures for floordiv/mod
    lines = Path(out).read_text().strip().splitlines()
    assert len(lines) == stats["n_written"]
    for line in lines:
        row = json.loads(line)
        assert "prompt" in row
        assert "answer" in row
        assert "subtype" in row
        assert row["subtype"] in ("deduce", "guess")
        assert "operator_family" in row


def test_generate_corpus_is_seed_reproducible(tmp_path):
    a = tmp_path / "a.jsonl"
    b = tmp_path / "b.jsonl"
    generate_corpus(n=30, out_path=str(a), seed=42)
    generate_corpus(n=30, out_path=str(b), seed=42)
    assert a.read_text() == b.read_text()
