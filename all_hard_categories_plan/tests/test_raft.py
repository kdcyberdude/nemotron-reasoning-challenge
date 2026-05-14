"""Tests for ahc.raft (rejection-sampling fine-tune helper)."""
from all_hard_categories_plan.ahc import raft


def test_raft_keeps_first_positive_per_prompt():
    def gen(prompt, k):
        return [f"{prompt}-c{i}" for i in range(k)]

    def verify(prompt, candidate):
        return candidate.endswith("-c1") or candidate.endswith("-c3")

    rows = [{"id": "1", "prompt": "p", "answer": "A"}]
    out = raft.run(rows, generate_fn=gen, verifier_fn=verify, k=4)
    assert len(out) == 1
    assert out[0]["candidate"].endswith("-c1")  # first positive wins


def test_raft_drops_prompt_when_no_positive():
    def gen(prompt, k):
        return [f"{prompt}-c{i}" for i in range(k)]

    def verify(prompt, candidate):
        return False

    rows = [{"id": "1", "prompt": "p", "answer": "A"}, {"id": "2", "prompt": "q", "answer": "B"}]
    out = raft.run(rows, generate_fn=gen, verifier_fn=verify, k=3)
    assert out == []
