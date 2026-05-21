#!/usr/bin/env python3
"""Benchmark equation_numeric_guess solver vs HEAD equation_numeric router."""
from __future__ import annotations

import importlib
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))

import nemotron_data.solvers.equation_numeric as eq

importlib.reload(eq)

HEAD = subprocess.check_output(
    ["git", "show", "HEAD:nemotron_data/solvers/equation_numeric.py"], text=True
)
ns: dict = {}
exec(compile(HEAD, "equation_numeric_head", "exec"), ns)

cur_ok = head_ok = 0
reg: list[str] = []
imp: list[str] = []

for p in sorted((REPO / "dataset/problems").glob("*.jsonl")):
    prob = json.loads(p.read_text().splitlines()[0])
    if prob.get("category") != "equation_numeric_guess":
        continue
    q, ex, a = prob["question"], prob["examples"], prob["answer"]
    c = eq.solve(q, ex) == a
    h = ns["solve"](q, ex) == a
    if c:
        cur_ok += 1
    if h:
        head_ok += 1
    if h and not c:
        reg.append(prob["id"])
    if c and not h:
        imp.append(prob["id"])

print(f"guess current {cur_ok}/136  HEAD {head_ok}/136")
print(f"regressions {len(reg)}  improvements {len(imp)}")
if imp:
    print("improvements:", " ".join(sorted(imp)[:30]), ("..." if len(imp) > 30 else ""))
if reg:
    print("regressions:", " ".join(sorted(reg)))
