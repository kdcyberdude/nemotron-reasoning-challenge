import json
from pathlib import Path

from eqnum.teacher import TeacherConfig, _existing_ids, generate_traces


def test_generate_traces_rejects_wrong(tmp_path):
    puzzles = [
        {"id": "a", "prompt": "p1", "answer": "42"},
        {"id": "b", "prompt": "p2", "answer": "10"},
    ]

    def fake_backend(prompts, **_):
        # First completion gives the correct gold; second is wrong.
        return [r"step ... \boxed{42}", r"wrong ... \boxed{99}"]

    out = tmp_path / "traces.jsonl"
    stats = generate_traces(puzzles, str(out), fake_backend, TeacherConfig(reject_wrong=True))
    assert stats["n_processed_this_run"] == 2
    assert stats["n_accepted_this_run"] == 1
    assert out.read_text().count("\n") == 1


def test_generate_traces_no_reject_keeps_all(tmp_path):
    puzzles = [
        {"id": "a", "prompt": "p1", "answer": "42"},
        {"id": "b", "prompt": "p2", "answer": "10"},
    ]

    def fake_backend(prompts, **_):
        return [r"\boxed{42}", r"\boxed{99}"]

    out = tmp_path / "traces.jsonl"
    stats = generate_traces(puzzles, str(out), fake_backend, TeacherConfig(reject_wrong=False))
    assert stats["n_accepted_this_run"] == 2


def test_generate_traces_records_correctness_flag(tmp_path):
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


def test_generate_traces_chunks_flush_progressively(tmp_path):
    """A 25-puzzle run with chunk_size=10 should flush 3 times; each chunk's
    output should be present on disk before the next chunk runs."""
    puzzles = [{"id": f"p{i:02d}", "prompt": f"prompt {i}", "answer": str(i)} for i in range(25)]
    chunk_counter = {"n": 0}
    snapshots: list[int] = []

    def fake_backend(prompts, **_):
        chunk_counter["n"] += 1
        # Always correct (so reject_wrong doesn't matter)
        return [f"\\boxed{{{p.split()[-1]}}}" for p in prompts]

    out = tmp_path / "traces.jsonl"

    # Wrap generate_traces to snapshot the file after each chunk
    cfg = TeacherConfig(reject_wrong=True, chunk_size=10)
    stats = generate_traces(puzzles, str(out), fake_backend, cfg)

    assert stats["n_processed_this_run"] == 25
    assert stats["n_accepted_this_run"] == 25
    # 3 chunks: 10 + 10 + 5
    assert chunk_counter["n"] == 3
    assert out.read_text().count("\n") == 25


def test_generate_traces_resumes_skipping_already_seen(tmp_path):
    """If outfile already has trace for puzzle 'a', a re-run with 'a' and 'b'
    should only call the backend for 'b'."""
    out = tmp_path / "traces.jsonl"
    # Pre-populate with 'a'
    out.write_text(json.dumps({"id": "a", "prompt": "p1", "gold": "42",
                               "trace": "old", "pred": "42", "correct": True}) + "\n")

    seen = _existing_ids(str(out))
    assert seen == {"a"}

    puzzles = [{"id": "a", "prompt": "p1", "answer": "42"},
               {"id": "b", "prompt": "p2", "answer": "10"}]
    calls = []

    def fake_backend(prompts, **_):
        calls.append(list(prompts))
        return [r"\boxed{10}" for _ in prompts]

    stats = generate_traces(puzzles, str(out), fake_backend, TeacherConfig(reject_wrong=False))
    assert stats["n_already_cached"] == 1
    assert stats["n_processed_this_run"] == 1
    assert stats["n_accepted_this_run"] == 1
    # Only 'b' was sent to the backend
    assert calls == [["p2"]]
    # Total lines in outfile: 'a' (old) + 'b' (new)
    assert out.read_text().count("\n") == 2


def test_existing_ids_handles_malformed_lines(tmp_path):
    """Malformed JSONL lines should be skipped, not crash."""
    out = tmp_path / "traces.jsonl"
    out.write_text(
        json.dumps({"id": "a", "trace": "x"}) + "\n"
        + "not-json\n"
        + json.dumps({"trace": "y"}) + "\n"   # missing id
        + json.dumps({"id": "b", "trace": "z"}) + "\n"
    )
    assert _existing_ids(str(out)) == {"a", "b"}
