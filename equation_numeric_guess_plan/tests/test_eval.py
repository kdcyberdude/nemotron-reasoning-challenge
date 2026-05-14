import csv
import json
from pathlib import Path

from eqnum.eval import run_eval


def _write_split_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "id", "prompt", "answer", "subtype", "operator_family", "probe_operator", "k_examples",
        ])
        w.writeheader()
        for r in rows:
            w.writerow(r)


def test_run_eval_with_fake_backend(tmp_path):
    csv_path = tmp_path / "split.csv"
    _write_split_csv(csv_path, [
        {"id": "1", "prompt": "p1", "answer": "42", "subtype": "deduce",
         "operator_family": "concat", "probe_operator": "+", "k_examples": "3"},
        {"id": "2", "prompt": "p2", "answer": "10", "subtype": "guess",
         "operator_family": "concat", "probe_operator": "@", "k_examples": "3"},
    ])

    def fake_backend(prompts, **_):
        return [r"reasoning... \boxed{42}" for _ in prompts]

    out = tmp_path / "eval.json"
    res = run_eval(split_csv=str(csv_path), out_json=str(out), backend_fn=fake_backend, exp_id="test")

    assert res["n_total"] == 2
    assert res["n_correct"] == 1
    assert out.exists()

    data = json.loads(out.read_text())
    assert data["exp_id"] == "test"
    assert data["accuracy"] == 0.5
    assert "wilson_low" in data and "wilson_high" in data
    assert data["preds"][0]["correct"] is True
    assert data["preds"][1]["correct"] is False


def test_run_eval_per_operator_breakdown(tmp_path):
    csv_path = tmp_path / "split.csv"
    _write_split_csv(csv_path, [
        {"id": "1", "prompt": "p", "answer": "42", "subtype": "deduce",
         "operator_family": "concat", "probe_operator": "+", "k_examples": "3"},
        {"id": "2", "prompt": "p", "answer": "42", "subtype": "deduce",
         "operator_family": "concat", "probe_operator": "+", "k_examples": "3"},
        {"id": "3", "prompt": "p", "answer": "10", "subtype": "guess",
         "operator_family": "mul", "probe_operator": "-", "k_examples": "3"},
    ])

    def fake_backend(prompts, **_):
        return [r"\boxed{42}", r"\boxed{wrong}", r"\boxed{10}"]

    out = tmp_path / "eval.json"
    res = run_eval(split_csv=str(csv_path), out_json=str(out), backend_fn=fake_backend, exp_id="test2")
    assert res["per_operator"]["+"]["n_total"] == 2
    assert res["per_operator"]["+"]["n_correct"] == 1
    assert res["per_operator"]["-"]["n_total"] == 1
    assert res["per_operator"]["-"]["n_correct"] == 1


def test_run_eval_handles_missing_boxed(tmp_path):
    csv_path = tmp_path / "split.csv"
    _write_split_csv(csv_path, [
        {"id": "1", "prompt": "p", "answer": "42", "subtype": "deduce",
         "operator_family": "concat", "probe_operator": "+", "k_examples": "3"},
    ])

    def fake_backend(prompts, **_):
        # No \boxed{} marker at all
        return ["here is some text without any boxed answer"]

    out = tmp_path / "eval.json"
    res = run_eval(split_csv=str(csv_path), out_json=str(out), backend_fn=fake_backend, exp_id="t3")
    assert res["n_correct"] == 0
    assert res["preds"][0]["pred"] == ""
