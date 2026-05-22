#!/usr/bin/env python3
"""Demo: rules that fit e2bb1d9f vs 10fdae00 training, and query outputs.

Run:
  uv run python nemotron_data/scripts/demo_e2bb_10fda_rules.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EXPR = re.compile(r"^(\d+)([^\d\s])(\d+)$")


def rev(s: str) -> str:
    return ("-" + s[1:][::-1]) if s.startswith("-") else s[::-1]


def apply_sub_ab(a: int, b: int) -> str:
    return str(a - b)


def apply_abs_diff(a: int, b: int) -> str:
    return str(abs(a - b))


def eval_tt(sa: str, sb: str, formula: str) -> tuple[str, str, str, str]:
    """True-True encoding used by both puzzles' fitting configs."""
    rax, rbx = sa[::-1], sb[::-1]
    ia, ib = int(rax), int(rbx)
    raw = apply_sub_ab(ia, ib) if formula == "sub_ab" else apply_abs_diff(ia, ib)
    out = rev(raw)
    return rax, rbx, raw, out


def check_train(rows: list[tuple[str, str, str]], formula: str) -> bool:
    ok = True
    for sa, sb, gold in rows:
        _, _, _, out = eval_tt(sa, sb, formula)
        if out != gold:
            ok = False
            print(f"    FAIL train {sa}-{sb}: want {gold!r}, got {out!r}")
    return ok


def main() -> None:
    puzzles = {
        "e2bb1d9f": {
            "train_minus": [("27", "76", "5")],
            "query": ("03", "94"),
            "gold": "-91",
        },
        "10fdae00": {
            "train_minus": [("97", "03", "94")],
            "query": ("03", "94"),  # placeholder overwritten
            "gold": "-47",
        },
    }
    puzzles["10fdae00"]["query"] = ("52", "99")

    print("Shared rule family (both puzzles):\n")
    print("  Encoding: rev_ops=True, rev_res=True  (reverse each operand, then reverse result digits)")
    print("  Formulas that fit the `-` training row:\n")

    for pid, data in puzzles.items():
        print("=" * 60)
        print(pid)
        print("=" * 60)
        for row in data["train_minus"]:
            print(f"  Train: {row[0]}-{row[1]} → {row[2]}")
        qa, qb = data["query"]
        print(f"  Query: {qa}-{qb}  (gold {data['gold']!r})\n")

        for formula in ("sub_ab", "abs_diff"):
            fits = check_train(data["train_minus"], formula)
            rax, rbx, raw, out = eval_tt(qa, qb, formula)
            mark = " <-- GOLD" if out == data["gold"] else ""
            print(f"  {formula:8} fits train? {fits}")
            print(f"           query: rev operands {rax},{rbx} → raw {raw!r} → answer {out!r}{mark}")
        print()

    print("Why the generic solver disagrees:\n")
    print("  e2bb1d9f: train 27<76 and query 03<94 → solver swaps to abs_diff → 91 (wrong).")
    print("  10fdae00: train 97>03 and query 52<99 → no swap → sub_ab → -47 (correct).")
    print()
    print("Current solver output:")
    import sys

    sys.path.insert(0, str(REPO))
    from nemotron_data.solvers import equation_numeric as eq

    for pid in puzzles:
        prob = json.loads((REPO / "dataset/problems" / f"{pid}.jsonl").read_text().splitlines()[0])
        print(f"  {pid}: {eq.solve(prob['question'], prob['examples'])!r}  (gold {prob['answer']!r})")


if __name__ == "__main__":
    main()
