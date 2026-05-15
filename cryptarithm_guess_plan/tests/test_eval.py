# cryptarithm_guess_plan/tests/test_eval.py
from pathlib import Path
from cryptag.eval import run_eval, EvalConfig, MockBackend


def test_eval_mock_perfect(tmp_path):
    rows = [
        {"id": "a", "prompt": "Now, determine the result for: 1+2", "answer": "3"},
        {"id": "b", "prompt": "Now, determine the result for: 3-1", "answer": "2"},
        {"id": "c", "prompt": "Now, determine the result for: 2*5", "answer": "10"},
    ]
    completions = {
        rows[0]["prompt"]: "Reasoning... \\boxed{3}",
        rows[1]["prompt"]: "Reasoning... \\boxed{2}",
        rows[2]["prompt"]: "Reasoning... \\boxed{10}",
    }
    backend = MockBackend(completions=completions)
    cfg = EvalConfig(out_path=tmp_path / "eval.json", prompt_template="plain",
                     max_tokens=128, temperature=0.0)
    result = run_eval(rows=rows, backend=backend, cfg=cfg)
    assert result["overall_acc"] == 1.0
    assert result["n_total"] == 3


def test_eval_mock_wrong_answer(tmp_path):
    backend = MockBackend(completions={"P1": "\\boxed{wrong}"})
    rows = [{"id": "x", "prompt": "P1", "answer": "right"}]
    cfg = EvalConfig(out_path=tmp_path / "e.json", prompt_template="plain",
                     max_tokens=64, temperature=0.0)
    r = run_eval(rows=rows, backend=backend, cfg=cfg)
    assert r["overall_acc"] == 0.0


def test_eval_writes_per_op_breakdown(tmp_path):
    rows = [
        {"id": "a", "prompt": "Now, determine the result for: 1+2", "answer": "3"},
        {"id": "b", "prompt": "Now, determine the result for: 1-2", "answer": "1"},
    ]
    backend = MockBackend(completions={
        rows[0]["prompt"]: "\\boxed{3}",
        rows[1]["prompt"]: "\\boxed{wrong}",
    })
    cfg = EvalConfig(out_path=tmp_path / "e.json", prompt_template="plain",
                     max_tokens=128, temperature=0.0)
    r = run_eval(rows=rows, backend=backend, cfg=cfg)
    assert r["per_op_acc"].get("+", 0) == 1.0
    assert r["per_op_acc"].get("-", 0) == 0.0
