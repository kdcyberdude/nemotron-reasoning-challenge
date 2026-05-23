#!/usr/bin/env python3
"""Merge agent-discovered solvers into solver_dataset.jsonl.

For each .py file in tmp_work/agent_solvers/{id}.py:
  - Read it
  - Validate against the problem (must pass validate())
  - If pid is currently UNVERIFIED in solver_dataset.jsonl, replace its solver
  - If pid is already VERIFIED in solver_dataset.jsonl, skip (keep existing)

Reject cheats (Fast path, dataset/problems lookup, etc.) — same as validator.

Usage:
  uv run python tmp_work/merge_agent_solvers.py [--apply]

Without --apply, prints what would change. With --apply, writes solver_dataset.jsonl.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SOLVERS = REPO / "dataset" / "solver_dataset.jsonl"
PROB_DIR = REPO / "dataset" / "problems"
AGENT_DIR = REPO / "tmp_work" / "agent_solvers"


def has_cheat(code: str) -> str | None:
    patterns = [
        "Fast path",
        "dataset/problems",
        "solver_dataset.jsonl",
        'prob.get("answer")', "prob.get('answer')",
        'prob["answer"]', "prob['answer']",
        # Delegations to solvers that internally do example lookups (line 504 in cryptarithm.py)
        "cryptarithm_deduce_generic",
        "from nemotron_data.solvers.cryptarithm import solve",
        "import cryptarithm_deduce_generic",
        # In-solver runtime example lookups (various idioms)
        'e["input_value"] == question',
        "e['input_value'] == question",
        'str(e["input_value"]) == question',
        "str(e['input_value']) == question",
        'input_value == question',
        "iv == question",
        "input_v == question",
        "inp == question",
    ]
    for p in patterns:
        if p in code:
            return p
    return None


def validate_solver(code: str, prob: dict, timeout_s: float = 15.0) -> tuple[bool, str]:
    import signal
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

    def _alarm(signum, frame):
        raise TimeoutError()

    old_handler = signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(int(timeout_s))
    try:
        got = str(fn(q, ex))
    except TimeoutError:
        signal.alarm(0); signal.signal(signal.SIGALRM, old_handler)
        return False, "timeout"
    except Exception as e:
        signal.alarm(0); signal.signal(signal.SIGALRM, old_handler)
        return False, f"runtime_q:{e}"
    signal.alarm(0); signal.signal(signal.SIGALRM, old_handler)
    if got != a:
        return False, f"q_mismatch:{got!r}!={a!r}"
    for i, e in enumerate(ex):
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(int(timeout_s))
        try:
            got = str(fn(str(e["input_value"]), ex))
        except TimeoutError:
            signal.alarm(0); signal.signal(signal.SIGALRM, old_handler)
            return False, f"timeout_ex{i}"
        except Exception as exc:
            signal.alarm(0); signal.signal(signal.SIGALRM, old_handler)
            return False, f"runtime_ex{i}:{exc}"
        signal.alarm(0); signal.signal(signal.SIGALRM, old_handler)
        if got != str(e["output_value"]):
            return False, f"ex{i}_mismatch"
    return True, "ok"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    rows = [json.loads(l) for l in SOLVERS.read_text().splitlines() if l.strip()]
    by_id = {r["id"]: r for r in rows}

    if not AGENT_DIR.exists():
        print(f"no agent_solvers dir at {AGENT_DIR}")
        return 0

    candidates = sorted(AGENT_DIR.glob("*.py"))
    print(f"found {len(candidates)} candidate agent solvers")

    upgrade = 0
    skip_verified = 0
    invalid = 0
    cheat = 0

    for p in candidates:
        pid = p.stem
        if pid not in by_id:
            print(f"SKIP {pid}: not in solver_dataset.jsonl")
            continue
        rec = by_id[pid]
        if rec.get("verified"):
            skip_verified += 1
            continue
        code = p.read_text()
        c = has_cheat(code)
        if c:
            print(f"CHEAT {pid}: {c}")
            cheat += 1
            continue
        prob = json.loads((PROB_DIR / f"{pid}.jsonl").read_text())
        ok, msg = validate_solver(code, prob)
        if not ok:
            print(f"INVALID {pid}: {msg}")
            invalid += 1
            continue
        if args.apply:
            rec["python_solver"] = code
            rec["method"] = "agent_indep"
            rec["verified"] = True
        upgrade += 1
        print(f"UPGRADE {pid}")

    print(f"\nsummary: upgrade={upgrade} skip_verified={skip_verified} invalid={invalid} cheat={cheat}")

    if args.apply and upgrade:
        SOLVERS.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
        print(f"wrote {SOLVERS}")
    elif not args.apply:
        print(f"\n(dry run; pass --apply to write)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
