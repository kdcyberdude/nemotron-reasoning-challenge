import json
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd

from crypta.teacher import (
    TeacherConfig,
    TeachResult,
    _estimate_cost,
    teach_many,
    teach_one,
)


class _FakeBlock:
    def __init__(self, text: str) -> None:
        self.type = "text"
        self.text = text


class _FakeUsage:
    def __init__(self, in_tok: int, out_tok: int) -> None:
        self.input_tokens = in_tok
        self.output_tokens = out_tok


class _FakeResponse:
    def __init__(self, text: str, in_tok: int, out_tok: int) -> None:
        self.content = [_FakeBlock(text)]
        self.usage = _FakeUsage(in_tok, out_tok)


def _fake_client(responses: list[str]) -> MagicMock:
    """Build a fake Anthropic client that yields the given responses in order."""
    client = MagicMock()
    counter = {"i": 0}

    def _create(**kwargs):
        i = counter["i"]
        counter["i"] += 1
        return _FakeResponse(responses[i], in_tok=50, out_tok=100)

    client.messages.create.side_effect = _create
    return client


def test_teach_one_extracts_and_verifies():
    cfg = TeacherConfig(model="claude-sonnet-4-6", max_tokens=512)
    client = _fake_client(["Let me think...\nThe answer is \\boxed{42}"])
    res = teach_one(prompt="What is 6*7?", gold="42", id_="p1", cfg=cfg, client=client)
    assert isinstance(res, TeachResult)
    assert res.id == "p1"
    assert res.predicted == "42"
    assert res.matches_gold is True
    assert res.input_tokens == 50
    assert res.output_tokens == 100
    assert res.model == "claude-sonnet-4-6"
    assert res.error is None
    assert res.cost_usd is not None and res.cost_usd > 0


def test_teach_one_records_mismatch():
    cfg = TeacherConfig()
    client = _fake_client(["\\boxed{99}"])
    res = teach_one(prompt="?", gold="42", id_="p2", cfg=cfg, client=client)
    assert res.predicted == "99"
    assert res.matches_gold is False


def test_teach_many_writes_jsonl_and_returns_stats(tmp_path: Path):
    cfg = TeacherConfig(max_tokens=64)
    rows = [
        {"id": "a", "prompt": "what is 2+2", "answer": "4"},
        {"id": "b", "prompt": "what is 3+3", "answer": "6"},
        {"id": "c", "prompt": "what is 5+5", "answer": "10"},
    ]
    responses = ["\\boxed{4}", "\\boxed{5}", "\\boxed{10}"]  # b is wrong on purpose

    # Patch in our fake client by monkey-patching teach_one's Anthropic import.
    # Easier: use the fact that teach_many constructs Anthropic() internally —
    # we replace anthropic.Anthropic with our fake before calling.
    import crypta.teacher as teacher_mod

    fake = _fake_client(responses)
    real_anthropic = teacher_mod.Anthropic
    teacher_mod.Anthropic = lambda: fake
    try:
        out = tmp_path / "traces.jsonl"
        stats = teach_many(rows, cfg, out, progress_every=100)
    finally:
        teacher_mod.Anthropic = real_anthropic

    assert stats["n_total"] == 3
    assert stats["n_matched"] == 2
    assert stats["n_errored"] == 0
    assert abs(stats["match_rate"] - 2 / 3) < 1e-9
    # File contents
    lines = [json.loads(ln) for ln in out.read_text().splitlines() if ln.strip()]
    assert len(lines) == 3
    assert [r["id"] for r in lines] == ["a", "b", "c"]
    assert lines[0]["matches_gold"] is True
    assert lines[1]["matches_gold"] is False
    assert lines[2]["matches_gold"] is True


def test_teach_many_resumes_skipping_done_ids(tmp_path: Path):
    cfg = TeacherConfig(max_tokens=64)
    rows = [
        {"id": "a", "prompt": "x", "answer": "1"},
        {"id": "b", "prompt": "y", "answer": "2"},
    ]
    out = tmp_path / "traces.jsonl"
    # Pre-seed `a` as already done.
    out.write_text(json.dumps({"id": "a", "matches_gold": True}) + "\n")

    import crypta.teacher as teacher_mod

    fake = _fake_client(["\\boxed{2}"])  # only one expected call (for "b")
    real_anthropic = teacher_mod.Anthropic
    teacher_mod.Anthropic = lambda: fake
    try:
        stats = teach_many(rows, cfg, out, progress_every=100)
    finally:
        teacher_mod.Anthropic = real_anthropic

    assert stats["n_total"] == 1  # only b was processed
    assert stats["n_matched"] == 1
    # File now has 2 entries
    lines = [json.loads(ln) for ln in out.read_text().splitlines() if ln.strip()]
    assert len(lines) == 2


def test_estimate_cost_for_known_model():
    cost = _estimate_cost("claude-sonnet-4-6", input_tokens=1_000_000, output_tokens=500_000)
    # 1M in × $3 + 0.5M out × $15 = $3 + $7.5 = $10.5
    assert cost is not None
    assert abs(cost - 10.5) < 1e-6


def test_estimate_cost_for_unknown_model_returns_none():
    cost = _estimate_cost("some-unknown-model-2099", input_tokens=1000, output_tokens=1000)
    assert cost is None
