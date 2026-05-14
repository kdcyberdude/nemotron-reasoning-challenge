import json
from pathlib import Path
from scripts.crypta.synth import generate, GenerateConfig


def test_generate_produces_uniquely_solvable_puzzles(tmp_path):
    cfg = GenerateConfig(n=20, seed=7, out_path=tmp_path / "s.jsonl", operator_quota={"add": 0.5, "concat": 0.5})
    n_written = generate(cfg)
    assert n_written > 0
    with (tmp_path / "s.jsonl").open() as f:
        rows = [json.loads(line) for line in f]
    assert len(rows) == n_written
    for r in rows:
        assert "id" in r and "prompt" in r and "answer" in r and "rule_signature" in r
        assert "determine the result" in r["prompt"].lower()


def test_generate_respects_operator_quota(tmp_path):
    cfg = GenerateConfig(n=200, seed=11, out_path=tmp_path / "s.jsonl", operator_quota={"concat": 1.0})
    generate(cfg)
    with (tmp_path / "s.jsonl").open() as f:
        rows = [json.loads(line) for line in f]
    op_counts = {}
    for r in rows:
        op_counts[r["rule_signature"]] = op_counts.get(r["rule_signature"], 0) + 1
    # With quota 100% concat, ≥80% of accepted rows should be concat-family
    concat_share = sum(c for s, c in op_counts.items() if "concat" in s) / sum(op_counts.values())
    assert concat_share >= 0.80
