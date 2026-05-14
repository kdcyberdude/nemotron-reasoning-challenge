from pathlib import Path

from eqnum.teacher import TeacherConfig, generate_traces


def test_generate_traces_rejects_wrong(tmp_path):
    puzzles = [
        {"id": "a", "prompt": "p1", "answer": "42"},
        {"id": "b", "prompt": "p2", "answer": "10"},
    ]

    def fake_backend(prompts, **_):
        # First trace ends with the correct gold; second is wrong.
        return [r"step ... \boxed{42}", r"wrong ... \boxed{99}"]

    out = tmp_path / "traces.jsonl"
    stats = generate_traces(puzzles, str(out), fake_backend, TeacherConfig(reject_wrong=True))
    assert stats["n_total"] == 2
    assert stats["n_accepted"] == 1
    lines = out.read_text().splitlines()
    assert len(lines) == 1


def test_generate_traces_no_reject_keeps_all(tmp_path):
    puzzles = [
        {"id": "a", "prompt": "p1", "answer": "42"},
        {"id": "b", "prompt": "p2", "answer": "10"},
    ]

    def fake_backend(prompts, **_):
        return [r"\boxed{42}", r"\boxed{99}"]

    out = tmp_path / "traces.jsonl"
    stats = generate_traces(puzzles, str(out), fake_backend, TeacherConfig(reject_wrong=False))
    assert stats["n_accepted"] == 2
    assert len(out.read_text().splitlines()) == 2


def test_generate_traces_records_correctness_flag(tmp_path):
    import json

    puzzles = [{"id": "a", "prompt": "p", "answer": "42"}]

    def fake_backend(prompts, **_):
        return [r"\boxed{42}"]

    out = tmp_path / "traces.jsonl"
    generate_traces(puzzles, str(out), fake_backend, TeacherConfig(reject_wrong=False))
    row = json.loads(out.read_text().splitlines()[0])
    assert row["correct"] is True
    assert row["pred"] == "42"
    assert row["gold"] == "42"
    assert "trace" in row
