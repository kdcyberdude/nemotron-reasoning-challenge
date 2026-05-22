#!/usr/bin/env python3
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))

import importlib
import nemotron_data.solvers.equation_numeric as eq

importlib.reload(eq)

HEAD = subprocess.check_output(
    ["git", "show", "HEAD:nemotron_data/solvers/equation_numeric.py"], text=True
)
ns = {}
exec(compile(HEAD, "h", "exec"), ns)

cur_ok = head_ok = 0
reg = imp = []
# Legacy: per-problem equation_numeric_<id>.py solvers removed; generic eqnum_deduce only.
TARGET: set[str] = set()

for p in sorted((REPO / "dataset/problems").glob("*.jsonl")):
    prob = json.loads(p.read_text().splitlines()[0])
    if prob.get("category") != "equation_numeric_deduce":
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

print(f"current {cur_ok}/596  HEAD {head_ok}/596")
print(f"regressions {len(reg)}  improvements {len(imp)}")
print(f"targets fixed {len([x for x in TARGET if x in imp])}/24")
if imp:
    print("improvements:", sorted(imp)[:20])
