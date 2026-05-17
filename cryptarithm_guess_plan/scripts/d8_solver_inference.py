#!/usr/bin/env python3
"""D8: Solver-augmented inference for cryptarithm_guess.

For puzzles where solver found n_hits=1 (unique bijection + query_semantic):
  - Extract bijection, qsem, transforms from gold_bijections.jsonl
  - Parse query from puzzle prompt
  - Compute correct answer

For other puzzles (n_hits=0 or n_hits=-1):
  - Predict concat(lhs_cipher, rhs_cipher) as fallback

Tests this approach on the 23 val puzzles.
"""
import json, csv, sys, re
from pathlib import Path

BASE = Path("/home/kd/Desktop/proj/kaggle/nemotron")
sys.path.insert(0, str(BASE))

# Import the teacher helper functions for decoding/encoding
from cryptarithm_guess_plan.cryptag.teacher_cot import _apply_op, _reverse_int

OP_CHARS = set("+-*/%|&^<>")


def parse_prompt(prompt, known_qop=None, known_ex_ops=None):
    """Extract (examples, query_lhs, query_rhs, query_op) from prompt.

    known_qop: the known query operator char (from gold_bijections.qop field)
    known_ex_ops: list of known example operator chars
    """
    examples = []
    query_lhs, query_rhs, query_op = "", "", ""

    # Build operator sets for parsing — must not confuse cipher symbols with ops
    # Use known ops if available, else fall back to heuristic OP_CHARS
    ex_op_set = set(known_ex_ops) if known_ex_ops else OP_CHARS
    all_known_ops = ex_op_set | ({known_qop} if known_qop else set())

    for line in prompt.split("\n"):
        line = line.strip()
        if not line:
            continue
        if "Now, determine the result for:" in line:
            query_part = line.split("Now, determine the result for:")[1].strip()
            if known_qop and known_qop in query_part:
                parts = query_part.split(known_qop, 1)
                query_lhs = parts[0].strip()
                query_rhs = parts[1].strip() if len(parts) > 1 else ""
                query_op = known_qop
            else:
                for c in query_part:
                    if c in all_known_ops:
                        parts = query_part.split(c, 1)
                        query_lhs = parts[0].strip()
                        query_rhs = parts[1].strip() if len(parts) > 1 else ""
                        query_op = c
                        break
        elif "=" in line:
            parts = line.split("=", 1)
            lhs_side = parts[0].strip()
            rhs_side = parts[1].strip()
            for c in lhs_side:
                if c in all_known_ops:
                    eparts = lhs_side.split(c, 1)
                    examples.append((eparts[0].strip(), eparts[1].strip(), c, rhs_side))
                    break
    return examples, query_lhs, query_rhs, query_op


def compute_answer(hit, query_lhs, query_rhs, query_op):
    """Compute the cipher answer given a unique solution hit."""
    mapping = hit["mapping"]  # symbol -> digit (int)
    qsem = hit["qsem"]
    rev_ops = hit.get("rev_ops", False)
    rev_res = hit.get("rev_res", False)
    drop_lz = hit.get("drop_lz", False)

    # Build bijection dicts
    sym_to_digit = {k: str(v) for k, v in mapping.items()}
    digit_to_sym = {v: k for k, v in mapping.items()}  # int -> sym

    # Decode query operands
    try:
        a_val = int("".join(sym_to_digit.get(c, "?") for c in query_lhs))
    except (ValueError, KeyError):
        return None, "Cannot decode query LHS"

    b_val = None
    if query_rhs:
        try:
            b_val = int("".join(sym_to_digit.get(c, "?") for c in query_rhs))
        except (ValueError, KeyError):
            return None, "Cannot decode query RHS"

    # Apply transforms
    a_for_op = _reverse_int(a_val) if rev_ops and a_val > 0 else a_val
    b_for_op = (_reverse_int(b_val) if rev_ops and b_val > 0 else b_val) if b_val is not None else None

    # Apply query semantic
    if b_for_op is not None:
        raw_result = _apply_op(a_for_op, b_for_op, qsem)
    else:
        raw_result = a_for_op

    if raw_result is None:
        return None, f"Operator {qsem} returned None"

    result_after_rev = _reverse_int(raw_result) if rev_res else raw_result
    result_str = str(result_after_rev)
    if drop_lz:
        result_str = result_str.lstrip("0") or "0"

    # Check all digits are in bijection
    if any(c not in "0123456789" for c in result_str):
        return None, f"Result {raw_result} has non-digit chars"

    try:
        encoded = "".join(digit_to_sym[int(d)] for d in result_str)
    except KeyError as e:
        return None, f"Result digit {e} not in bijection"

    return encoded, "OK"


def main():
    # Load val split
    with open(BASE / "cryptarithm_guess_plan/data/splits/guess_splits.json") as f:
        splits = json.load(f)
    val_ids = set(splits["guess_val"])

    # Load gold bijections
    gold = {}
    with open(BASE / "cryptarithm_guess_plan/data/gold_bijections.jsonl") as f:
        for line in f:
            row = json.loads(line)
            if row["id"] in val_ids:
                gold[row["id"]] = row

    # Load puzzle prompts and gold answers
    val_data = {}
    with open(BASE / "dataset/train.csv") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["id"] in val_ids:
                val_data[row["id"]] = row

    print(f"Val puzzles: {len(val_ids)}")
    print()

    # Run D8 inference
    correct = 0
    solver_correct = 0
    concat_correct = 0
    results = []

    for pid in sorted(val_ids):
        row = val_data.get(pid, {})
        gold_row = gold.get(pid, {})
        gold_answer = row.get("answer", "")
        prompt = row.get("prompt", "")

        n_hits = gold_row.get("n_hits", -1)
        all_hits = gold_row.get("all_hits", [])

        # Parse prompt using known op chars from gold_bijections when available
        qop = gold_row.get("qop", "")
        ex_ops = gold_row.get("ex_ops", [])
        examples, query_lhs, query_rhs, query_op = parse_prompt(prompt, known_qop=qop, known_ex_ops=ex_ops)

        # D8 strategy
        if n_hits == 1 and all_hits:
            # Use solver result
            hit = all_hits[0]
            pred, status = compute_answer(hit, query_lhs, query_rhs, query_op)
            method = "solver"
            if status != "OK":
                pred = query_lhs + query_rhs  # fallback to concat
                method = "solver_failed_concat"
        else:
            # Concat fallback
            pred = query_lhs + query_rhs
            method = "concat"

        match = (pred == gold_answer) if pred is not None else False
        if match:
            correct += 1
            if method == "solver":
                solver_correct += 1
            else:
                concat_correct += 1

        results.append((pid, gold_answer, pred, method, match, n_hits))
        print(f"  {pid}: gold={gold_answer!r:10s} pred={pred!r:10s} method={method:20s} {'✓' if match else '✗'} (n_hits={n_hits})")

    print()
    print(f"D8 val accuracy: {correct}/{len(val_ids)} = {correct/len(val_ids)*100:.1f}%")
    print(f"  solver correct: {solver_correct}")
    print(f"  concat correct: {concat_correct}")

    # Compare to baselines
    print()
    print("=== Baseline comparison ===")
    print(f"SFT (D1-D7):    0/23 = 0.0%")
    print(f"D8 (solver+concat): {correct}/23 = {correct/23*100:.1f}%")


if __name__ == "__main__":
    main()
