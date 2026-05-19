#!/usr/bin/env python3
"""Merge solver_dataset.jsonl + problems/*.jsonl into data.json for Astrid."""
import json
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(ROOT, "..", "dataset")
SOLVER_FILE = os.path.join(DATASET_DIR, "solver_dataset.jsonl")
PROBLEMS_DIR = os.path.join(DATASET_DIR, "problems")
FAILED_FILE = os.path.join(DATASET_DIR, "failed_predictions.jsonl")
OUT = os.path.join(ROOT, "data.json")

print("Loading failed predictions...")
failed = {}
with open(FAILED_FILE) as f:
    for line in f:
        d = json.loads(line)
        failed[d["id"]] = d.get("prediction", "")
print(f"Loaded {len(failed)} failures")

print("Loading solvers...")
solvers = {}
with open(SOLVER_FILE) as f:
    for line in f:
        d = json.loads(line)
        solvers[d["id"]] = d

print(f"Loaded {len(solvers)} solvers")

print("Loading problems...")
problems = []
for fname in os.listdir(PROBLEMS_DIR):
    if not fname.endswith(".jsonl"):
        continue
    pid = fname[:-6]
    with open(os.path.join(PROBLEMS_DIR, fname)) as f:
        prob = json.loads(f.readline())
    solver = solvers.get(pid, {})
    prediction = failed.get(pid)
    problems.append({
        "id": prob["id"],
        "category": prob["category"],
        "prompt": prob["prompt"],
        "answer": prob["answer"],
        "examples": prob.get("examples", []),
        "question": prob.get("question", ""),
        "solver": solver.get("python_solver", ""),
        "method": solver.get("method", ""),
        "verified": solver.get("verified", False),
        "failed": prediction is not None,
        "prediction": prediction if prediction is not None else None,
    })

problems.sort(key=lambda p: (p["category"], p["id"]))
print(f"Loaded {len(problems)} problems")

with open(OUT, "w") as f:
    json.dump(problems, f, separators=(",", ":"))

size_mb = os.path.getsize(OUT) / 1_000_000
print(f"Written to {OUT} ({size_mb:.1f} MB)")
