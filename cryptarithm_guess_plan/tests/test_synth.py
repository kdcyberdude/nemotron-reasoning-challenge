"""Tests for the synthetic puzzle generator (Task 5 / F4)."""
import random
from cryptag.synth import generate_puzzle, generate_batch, SynthConfig


def test_generate_one_verified_puzzle():
    """Single puzzle should generate successfully and have correct structure."""
    cfg = SynthConfig(seed=42)
    p = generate_puzzle(cfg, random.Random(42))
    assert p is not None, "generate_puzzle returned None (all retries exhausted)"
    assert "prompt" in p
    assert "answer" in p
    assert "rule" in p
    assert "id" in p
    assert "digit_map" in p
    assert "example_count" in p
    # Verify the answer is a non-empty string of symbols (not digits)
    assert len(p["answer"]) > 0
    # Verify the forward-verify flag: puzzle is correct by construction
    # (solver_verified may be False since solver_verify=False by default)
    assert isinstance(p.get("solver_verified"), bool)


def test_generate_batch_size():
    """Batch generation should yield at least 15 of 20 requested puzzles."""
    cfg = SynthConfig(seed=7)
    batch = generate_batch(cfg, n=20)
    assert len(batch) >= 15, f"only generated {len(batch)} of 20 (loose budget)"
    for p in batch:
        assert "prompt" in p, f"missing 'prompt' in puzzle {p.get('id')}"
        assert "answer" in p, f"missing 'answer' in puzzle {p.get('id')}"
        assert "rule" in p, f"missing 'rule' in puzzle {p.get('id')}"
        assert "id" in p, f"missing 'id' in puzzle {p}"


def test_query_op_not_in_examples():
    """OOD property: query operator must not appear in any example line."""
    cfg = SynthConfig(seed=11)
    batch = generate_batch(cfg, n=20)
    assert len(batch) >= 10, f"too few puzzles: {len(batch)}"
    OP_CHARS = set("+-*/%|&^<>")
    for p in batch:
        parts = p["prompt"].split("Now, determine the result for:")
        assert len(parts) == 2, f"Unexpected prompt structure in {p['id']}"
        example_block = parts[0]
        query_block = parts[1]
        example_ops: set[str] = set()
        for line in example_block.splitlines():
            if "=" in line:
                lhs = line.partition("=")[0]
                example_ops.update(c for c in lhs if c in OP_CHARS)
        query_ops = {c for c in query_block if c in OP_CHARS}
        # OOD property: query op must NOT appear in any example
        assert example_ops & query_ops == set(), (
            f"OOD violated for puzzle {p['id']}: "
            f"example_ops={example_ops}, query_ops={query_ops}"
        )


def test_gold_answer_by_construction():
    """Verify gold answers are correct by re-applying the rule manually."""
    cfg = SynthConfig(seed=99)
    batch = generate_batch(cfg, n=10)
    assert len(batch) >= 8, f"too few puzzles: {len(batch)}"
    for p in batch:
        digit_map = p["digit_map"]
        answer = p["answer"]
        rule = p["rule"]
        query_op_sem = rule["query_op_semantic"]
        transform = rule["transform"]
        rev_ops = transform["rev_ops"]
        rev_res = transform["rev_res"]
        drop_lz = transform["drop_lz"]

        from cryptag.solver_v2 import OP_FUNCS, _reverse_int
        inv = {v: k for k, v in digit_map.items()}
        sym_to_digit = {k: str(v) for k, v in digit_map.items()}

        # Decode query operands
        query_line = p["prompt"].split("Now, determine the result for:")[1].strip()
        OP_CHARS = set("+-*/%|&^<>")
        op_char = next(c for c in query_line if c in OP_CHARS)
        lhs, _, rhs = query_line.partition(op_char)
        a_str = "".join(sym_to_digit[c] for c in lhs.strip() if c in sym_to_digit)
        b_str = "".join(sym_to_digit[c] for c in rhs.strip() if c in sym_to_digit)
        a, b = int(a_str), int(b_str)

        # Apply transform
        if rev_ops:
            a = _reverse_int(a) if a > 0 else 0
            b = _reverse_int(b) if b > 0 else 0
        fn = OP_FUNCS[query_op_sem]
        r = fn(a, b)
        assert r is not None and r >= 0, f"Rule produced invalid result for {p['id']}"
        if rev_res:
            r = _reverse_int(r)
        r_str = str(r)
        if drop_lz:
            r_str = r_str.lstrip("0") or "0"
        expected = "".join(inv[int(d)] for d in r_str)
        assert expected == answer, (
            f"Construction mismatch for {p['id']}: expected {expected!r}, got {answer!r}"
        )
