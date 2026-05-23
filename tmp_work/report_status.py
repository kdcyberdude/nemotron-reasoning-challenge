#!/usr/bin/env python3
"""Report current cryptarithm_deduce status.

Counts:
- verified vs unverified in solver_dataset.jsonl
- by method
- agent solvers in tmp_work/agent_solvers/ that validate (and would upgrade)
"""
from __future__ import annotations
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SOLVERS = REPO / "dataset" / "solver_dataset.jsonl"
AGENT_DIR = REPO / "tmp_work" / "agent_solvers"


def has_cheat(code: str) -> str | None:
    for p in [
        "Fast path",
        "dataset/problems",
        "solver_dataset.jsonl",
        'prob.get("answer")', "prob.get('answer')",
        'prob["answer"]', "prob['answer']",
    ]:
        if p in code:
            return p
    return None


def validate_solver(code: str, prob: dict) -> tuple[bool, str]:
    ns: dict = {}
    try:
        exec(compile(code, "<s>", "exec"), ns)
    except Exception as e:
        return False, f"compile:{e}"
    fn = ns.get("solve")
    if fn is None:
        return False, "no_solve"
    ex = prob["examples"]
    q = str(prob["question"])
    a = str(prob["answer"])
    try:
        if str(fn(q, ex)) != a:
            return False, "q_mismatch"
    except Exception as e:
        return False, f"runtime_q:{e}"
    for i, e in enumerate(ex):
        try:
            if str(fn(str(e["input_value"]), ex)) != str(e["output_value"]):
                return False, f"ex{i}_mismatch"
        except Exception as exc:
            return False, f"runtime_ex{i}:{exc}"
    return True, "ok"


def main() -> int:
    rows = [json.loads(l) for l in SOLVERS.read_text().splitlines() if l.strip()]
    cd = [r for r in rows if r.get("category") == "cryptarithm_deduce"]
    verified = sum(1 for r in cd if r.get("verified"))
    unverified = len(cd) - verified
    methods = Counter(r.get("method", "?") for r in cd if r.get("verified"))
    print(f"cryptarithm_deduce: {len(cd)} total, {verified} verified, {unverified} unverified")
    print("methods:", methods.most_common(10))

    # Agent solvers
    if AGENT_DIR.exists():
        ag = sorted(AGENT_DIR.glob("*.py"))
        ok_new = 0
        ok_dup = 0
        bad = 0
        cheat = 0
        ok_ids = []
        bad_ids = []
        for p in ag:
            pid = p.stem
            code = p.read_text()
            c = has_cheat(code)
            if c:
                cheat += 1
                continue
            rec = next((r for r in cd if r["id"] == pid), None)
            if rec is None:
                continue
            prob_path = REPO / "dataset" / "problems" / f"{pid}.jsonl"
            prob = json.loads(prob_path.read_text())
            ok, msg = validate_solver(code, prob)
            if not ok:
                bad += 1
                bad_ids.append((pid, msg))
                continue
            if rec.get("verified"):
                ok_dup += 1
            else:
                ok_new += 1
                ok_ids.append(pid)
        print(f"\nagent_solvers: {len(ag)} files; valid_new={ok_new} valid_dup_already_verified={ok_dup} invalid={bad} cheats={cheat}")
        if ok_ids:
            print(f"  new IDs to upgrade: {ok_ids[:30]}{'...' if len(ok_ids)>30 else ''}")
        if bad_ids[:5]:
            print(f"  invalid samples: {bad_ids[:5]}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
