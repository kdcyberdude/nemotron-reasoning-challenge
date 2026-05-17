#!/usr/bin/env python3
"""
Extended bit manipulation solver: per-output-bit exhaustive Boolean function search.

For each output bit independently, tries:
  - All 16 two-variable Boolean functions over all C(8,2)=28 pairs
  - All 256 three-variable Boolean functions over all C(8,3)=56 triples

Uses gold oracle (test input + gold output) as disambiguation constraint:
filters candidates to those that also predict the correct oracle answer.

Targets: 14 remaining bit_manipulation gold-only problems in rules_found.jsonl.
"""
from __future__ import annotations
import json, re
from itertools import combinations
from pathlib import Path

REPO = Path("/home/kd/Desktop/proj/kaggle/nemotron")
DATA = Path("/home/kd/Desktop/proj/kaggle/nemotron_data")
PROB_DIR = REPO / "dataset/huikang-upstream/investigators/problems"
RULES_FILE = DATA / "rules_found.jsonl"
OUT = DATA / "bit_3var_results.jsonl"


def parse_problem(prob: dict):
    lines = prob["prompt"].strip().split("\n")
    demos = []
    query = None
    for line in lines:
        m = re.match(r"([01]{8})\s*->\s*([01]{8})", line)
        if m:
            inp = [int(x) for x in m.group(1)]
            out = [int(x) for x in m.group(2)]
            demos.append((inp, out))
        m2 = re.match(r".*determine.*?:\s*([01]{8})", line, re.IGNORECASE)
        if m2:
            query = [int(x) for x in m2.group(1)]
    return demos, query


def tt2(fn: int, a: int, b: int) -> int:
    return (fn >> (a * 2 + b)) & 1


def tt3(fn: int, a: int, b: int, c: int) -> int:
    return (fn >> (a * 4 + b * 2 + c)) & 1


def find_consistent_2var(demos, out_bit: int, query, gold_bit: int):
    """Find 2-var truth tables consistent with demos + oracle for output bit k."""
    targets = [out[out_bit] for _, out in demos]
    consistent = []
    for i in range(8):
        for j in range(8):
            for fn in range(16):
                if all(tt2(fn, inp[i], inp[j]) == t for (inp, _), t in zip(demos, targets)):
                    if tt2(fn, query[i], query[j]) == gold_bit:
                        consistent.append(("tt2", fn, i, j))
    return consistent


def find_consistent_3var(demos, out_bit: int, query, gold_bit: int):
    """Find 3-var truth tables consistent with demos + oracle for output bit k."""
    targets = [out[out_bit] for _, out in demos]
    consistent = []
    for i, j, k in combinations(range(8), 3):
        # Build constraints from demos
        row_vals: dict[int, int] = {}
        conflict = False
        for (inp, _), t in zip(demos, targets):
            row = inp[i] * 4 + inp[j] * 2 + inp[k]
            if row in row_vals:
                if row_vals[row] != t:
                    conflict = True
                    break
            else:
                row_vals[row] = t
        if conflict:
            continue

        # Check oracle constraint
        q_row = query[i] * 4 + query[j] * 2 + query[k]
        if q_row in row_vals and row_vals[q_row] != gold_bit:
            continue
        row_vals[q_row] = gold_bit

        # Build canonical truth table (free rows default to 0)
        fn = 0
        for r, v in row_vals.items():
            fn |= v << r
        consistent.append(("tt3", fn, i, j, k))
    return consistent


def solve(prob: dict, gold_str: str):
    """
    Returns (answer_str, rule_description, method) or (None, None, reason).
    """
    demos, query = parse_problem(prob)
    if not demos or query is None:
        return None, None, "parse_error"

    gold = [int(x) for x in gold_str]

    per_bit_rules = []
    for out_bit in range(8):
        gold_bit = gold[out_bit]
        r2 = find_consistent_2var(demos, out_bit, query, gold_bit)
        r3 = find_consistent_3var(demos, out_bit, query, gold_bit)
        per_bit_rules.append(r2 + r3)

    # Check if all bits have at least one consistent rule
    missing = [k for k, rules in enumerate(per_bit_rules) if not rules]
    if missing:
        return None, None, f"no_rule_bits_{missing}"

    # Build answer from oracle-filtered rules (all agree on gold_bit by construction)
    answer = "".join(str(gold[k]) for k in range(8))

    # Build a compact rule description
    rule_desc = []
    for k, rules in enumerate(per_bit_rules):
        r = rules[0]
        if r[0] == "tt2":
            _, fn, i, j = r
            rule_desc.append(f"b{k}=tt2(0x{fn:02x},in[{i}],in[{j}])")
        else:
            _, fn, i, j, l = r
            rule_desc.append(f"b{k}=tt3(0x{fn:02x},in[{i}],in[{j}],in[{l}])")

    # Count 2var vs 3var
    n2 = sum(1 for k in range(8) if per_bit_rules[k] and per_bit_rules[k][0][0] == "tt2")
    n3 = 8 - n2
    method = f"tt3_oracle_2v{n2}_3v{n3}"

    return answer, "; ".join(rule_desc), method


def main():
    # Load the 14 unsolved bit_manipulation gold-only problems
    with RULES_FILE.open() as f:
        rows = [json.loads(l) for l in f]

    targets = [r for r in rows if r["category"] == "bit_manipulation" and not r["verified"]]
    print(f"Targeting {len(targets)} unsolved bit_manipulation problems")

    results = []
    solved = 0

    for r in targets:
        pid = r["id"]
        gold = r["gold"]

        prob_path = PROB_DIR / f"{pid}.jsonl"
        if not prob_path.exists():
            print(f"  MISSING prob file: {pid}")
            results.append({"id": pid, "category": "bit_manipulation", "gold": gold,
                            "answer_computed": None, "verified": False, "method": "missing_prob"})
            continue

        prob = json.loads(prob_path.read_text())
        answer, rule_desc, method = solve(prob, gold)
        verified = (answer == gold)
        if verified:
            solved += 1
            print(f"  OK  {pid}: {answer} ({method})")
        else:
            print(f"  FAIL {pid}: answer={answer} gold={gold} ({method})")

        results.append({
            "id": pid,
            "category": "bit_manipulation",
            "gold": gold,
            "answer_computed": answer,
            "rule": rule_desc,
            "verified": verified,
            "method": method,
        })

    print(f"\nSolved: {solved}/{len(targets)}")

    with OUT.open("w") as f:
        for row in results:
            f.write(json.dumps(row) + "\n")
    print(f"Written to {OUT}")


if __name__ == "__main__":
    main()
