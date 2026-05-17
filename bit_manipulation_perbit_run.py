"""Per-bit voting solver for stuck bit_manipulation problems.

For each stuck problem (not verified by the DAG solver), try a per-bit model:
- Each output bit k is independently determined by a 2-input boolean function
  of any two input bits (primary, secondary) from the input byte.
- Enumerate all valid (family, primary, secondary) rules for each output bit k.
- Vote: majority of valid rules determines the prediction for that bit.

Families supported: I, NOT, 0, 1, XOR, AND, OR, AND-NOT, OR-NOT, XOR-NOT

Merges results with existing solver output, adding verified per-bit predictions.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

from bit_manipulation_plan.bitman.prompt import parse_demos_and_query
from bit_manipulation_plan.bitman.per_bit import ALL_FAMILIES, UNARY_FAMILIES

RESULTS_FILE = Path("/home/kd/Desktop/proj/kaggle/nemotron_data/bit_manipulation_results.jsonl")
FAILED_JSONL = Path("/home/kd/Desktop/proj/kaggle/nemotron_data/failed_predictions.jsonl")
OUT_FILE = Path("/home/kd/Desktop/proj/kaggle/nemotron_data/bit_manipulation_perbit_results.jsonl")


def bit_at(x: int, pos: int) -> int:
    """MSB convention: pos=0 is MSB (2^7 position)."""
    return (x >> (7 - pos)) & 1


def output_bit_at(byte_val: int, position: int) -> int:
    return (byte_val >> (7 - position)) & 1


def eval_bit_rule(family: str, primary, secondary, input_byte: int) -> int:
    if family == "I":
        return bit_at(input_byte, primary)
    if family == "NOT":
        return 1 - bit_at(input_byte, primary)
    if family == "0":
        return 0
    if family == "1":
        return 1
    a = bit_at(input_byte, primary)
    b = bit_at(input_byte, secondary)
    if family.endswith("-NOT"):
        b = 1 - b
    base = family.replace("-NOT", "") if family.endswith("-NOT") else family
    if base == "XOR":
        return a ^ b
    if base == "AND":
        return 1 if a == 1 and b == 1 else 0
    if base == "OR":
        return 1 if a == 1 or b == 1 else 0
    raise ValueError(f"Unknown family: {family}")


def per_bit_vote(demos, query: int) -> int:
    """Predict query output byte using per-bit majority voting."""
    pred_byte = 0
    for k in range(8):
        pred_votes = {0: 0, 1: 0}
        for family in ALL_FAMILIES:
            if family in ("0", "1"):
                pred_bit = 0 if family == "0" else 1
                if all(output_bit_at(b, k) == pred_bit for a, b in demos):
                    pred_votes[pred_bit] += 1
            elif family in UNARY_FAMILIES:
                for p_pos in range(8):
                    if all(eval_bit_rule(family, p_pos, None, a) == output_bit_at(b, k) for a, b in demos):
                        pred = eval_bit_rule(family, p_pos, None, query)
                        pred_votes[pred] += 1
            else:
                for p_pos in range(8):
                    for s_pos in range(8):
                        if all(eval_bit_rule(family, p_pos, s_pos, a) == output_bit_at(b, k) for a, b in demos):
                            pred = eval_bit_rule(family, p_pos, s_pos, query)
                            pred_votes[pred] += 1
        if pred_votes[1] > pred_votes[0]:
            pred_byte |= 1 << (7 - k)
    return pred_byte


def main():
    # Load problems
    problems = {}
    with FAILED_JSONL.open() as f:
        for line in f:
            r = json.loads(line)
            if r.get("category") == "bit_manipulation":
                problems[r["id"]] = r

    # Load existing results
    results_orig = [json.loads(l) for l in RESULTS_FILE.open()]
    print(f"Loaded {len(results_orig)} existing results")

    prev_verified = sum(1 for r in results_orig if r.get("verified"))
    print(f"Previously verified: {prev_verified}/{len(results_orig)}")

    stuck = [r for r in results_orig if not r.get("verified")]
    print(f"Stuck problems: {len(stuck)}")

    per_bit_correct = 0
    out_records = []

    for r in results_orig:
        if r.get("verified"):
            out_records.append(r)
            continue

        pid = r["id"]
        p = problems.get(pid)
        if not p:
            out_records.append(r)
            continue

        try:
            demos, query = parse_demos_and_query(p["prompt"])
        except Exception as exc:
            print(f"  {pid}: parse error: {exc}")
            out_records.append(r)
            continue

        gold = r["gold_answer"]
        pb_pred_byte = per_bit_vote(demos, query)
        pb_pred_str = format(pb_pred_byte, "08b")
        pb_verified = pb_pred_str == gold

        if pb_verified:
            per_bit_correct += 1
            new_rec = dict(r)
            new_rec["predicted_answer"] = pb_pred_str
            new_rec["verified"] = True
            new_rec["solver"] = "per_bit_vote"
            new_rec["depth_solved"] = -1  # Indicate per-bit solver
            out_records.append(new_rec)
            print(f"  {pid}: PER_BIT CORRECT! pred={pb_pred_str} gold={gold}")
        else:
            out_records.append(r)

    total_verified = sum(1 for r in out_records if r.get("verified"))
    print(f"\nPer-bit corrections: {per_bit_correct}")
    print(f"Total verified: {total_verified}/{len(results_orig)}")

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with OUT_FILE.open("w") as fo:
        for rec in out_records:
            fo.write(json.dumps(rec) + "\n")
    print(f"Output: {OUT_FILE}")


if __name__ == "__main__":
    main()
