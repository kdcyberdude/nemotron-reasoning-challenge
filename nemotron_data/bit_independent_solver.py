#!/usr/bin/env python3
"""
Non-oracle independent bit_manipulation solver.

For each output bit, exhaustively searches 2-var and 3-var Boolean truth tables
using ONLY training examples (no gold answer). Returns prediction based on
consensus among consistent rules.

Strategy per output bit:
  1. 2-var search: collect predictions from all consistent (fn, i, j) combos
  2. If all 2-var agree → use that prediction (confident)
  3. Else: 3-var search — only use triples where training examples pin the query row
  4. If all constrained 3-var agree → use that
  5. Else: majority vote from all 2-var + constrained 3-var predictions
"""
from __future__ import annotations
import json, re
from itertools import combinations
from pathlib import Path
from collections import Counter

REPO = Path("/home/kd/Desktop/proj/kaggle/nemotron")
DATA = Path("/home/kd/Desktop/proj/kaggle/nemotron_data")
PROB_DIR = REPO / "dataset/huikang-upstream/investigators/problems"
RULES_FILE = DATA / "rules_found.jsonl"
OUT = DATA / "bit_independent_results.jsonl"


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


def solve_bit_independent(demos, query):
    """
    Returns (answer_str, confidence, method) or (None, 0, reason).

    confidence = fraction of output bits with unanimous rule agreement.
    """
    if not demos or query is None:
        return None, 0, "no_data"

    per_bit_preds = []
    methods = []

    for out_bit in range(8):
        targets = [out[out_bit] for _, out in demos]

        # ── 2-var search ─────────────────────────────────────────────────────
        preds_2v = []
        for i in range(8):
            for j in range(8):
                for fn in range(16):
                    if all(tt2(fn, inp[i], inp[j]) == t for (inp, _), t in zip(demos, targets)):
                        preds_2v.append(tt2(fn, query[i], query[j]))

        unique_2v = set(preds_2v)
        if len(unique_2v) == 1:
            per_bit_preds.append(unique_2v.pop())
            methods.append("2v_unanimous")
            continue

        # ── 3-var search (only when query row is pinned by training) ─────────
        preds_3v = []
        for i, j, k in combinations(range(8), 3):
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

            q_row = query[i] * 4 + query[j] * 2 + query[k]
            if q_row in row_vals:
                preds_3v.append(row_vals[q_row])

        unique_3v = set(preds_3v)
        if len(unique_3v) == 1:
            per_bit_preds.append(unique_3v.pop())
            methods.append("3v_unanimous")
            continue

        # ── Majority vote over combined predictions ───────────────────────────
        all_preds = preds_2v + preds_3v
        if not all_preds:
            return None, 0, f"no_consistent_bit_{out_bit}"

        c = Counter(all_preds)
        most_common_bit, most_count = c.most_common(1)[0]
        per_bit_preds.append(most_common_bit)
        methods.append(f"majority_{most_count}/{len(all_preds)}")

    confidence = sum(1 for m in methods if "unanimous" in m) / 8
    method = f"tt3_independent_conf{confidence:.2f}"
    return "".join(str(b) for b in per_bit_preds), confidence, method


def solve(prob: dict):
    demos, query = parse_problem(prob)
    pred, conf, method = solve_bit_independent(demos, query)
    return pred, conf, method


def main():
    with RULES_FILE.open() as f:
        rows = [json.loads(l) for l in f]

    # Target: bit_manipulation problems with oracle-mode solutions (method starts with tt3_oracle)
    targets = [r for r in rows
               if r["category"] == "bit_manipulation"
               and r.get("method", "").startswith("tt3_oracle")]
    print(f"Targeting {len(targets)} oracle bit_manipulation problems")

    results = []
    solved = 0
    unanimous_all = 0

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
        pred, conf, method = solve(prob)
        verified = (pred == gold)

        if verified:
            solved += 1
            conf_str = f"conf={conf:.2f}"
            print(f"  OK  {pid}: {pred}  {conf_str} ({method})")
        else:
            print(f"  FAIL {pid}: computed={pred} gold={gold} conf={conf:.2f}")

        if conf == 1.0:
            unanimous_all += 1

        results.append({
            "id": pid,
            "category": "bit_manipulation",
            "gold": gold,
            "answer_computed": pred,
            "confidence": conf,
            "verified": verified,
            "method": method,
        })

    print(f"\nSolved: {solved}/{len(targets)}  (unanimous on all bits: {unanimous_all})")

    with OUT.open("w") as f:
        for row in results:
            f.write(json.dumps(row) + "\n")
    print(f"Written to {OUT}")


if __name__ == "__main__":
    main()
