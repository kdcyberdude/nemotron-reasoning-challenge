"""CSP-based cryptarithm oracle solver.

Each problem: 5-char expression LHS = RHS where:
  - LHS[0:2] = left operand (2 digit chars)
  - LHS[2]   = operator char (standard +,-,*,/ or encoded)
  - LHS[3:5] = right operand (2 digit chars)
  - RHS      = result (2-4 digit chars, encoded)

Oracle mode: we have the gold answer, use it to verify.
Bijective digit char → digit (0-9) mapping assumed.
"""
from __future__ import annotations
import json, re, time
from itertools import permutations, product
from pathlib import Path

FAILED = Path("/home/kd/Desktop/proj/kaggle/nemotron_data/failed_predictions.jsonl")
ENSEMBLE = Path("/home/kd/Desktop/proj/kaggle/nemotron_data/crypto_solver/ensemble_v4.jsonl")
OUT = Path("/home/kd/Desktop/proj/kaggle/nemotron_data/crypto_csp_results.jsonl")

STANDARD_OPS = set("+-*/")


def parse_problem(prompt: str):
    examples = []
    query = None
    for line in prompt.strip().split("\n"):
        line = line.strip()
        if not line:
            continue
        if "determine" in line.lower():
            m = re.search(r"for:\s*(.+)", line)
            if m:
                query = m.group(1).strip()
            continue
        if any(kw in line.lower() for kw in ("alice", "rules", "examples", "wonderland")):
            continue
        m = re.match(r"^(.+?)\s*=\s*(.+?)\s*$", line)
        if m:
            lhs, rhs = m.group(1).strip(), m.group(2).strip()
            if len(lhs) == 5:
                examples.append((lhs, rhs))
    return examples, query


def eval_op(l: int, op: str, r: int):
    if op == "+":
        return l + r
    if op == "-":
        return l - r
    if op == "*":
        return l * r
    if op == "/":
        if r == 0:
            return None
        if l % r != 0:
            return None
        return l // r
    return None


def decode_int(s: str, mapping: dict) -> int | None:
    """Decode a string of chars to an integer using mapping. Returns None if any char missing."""
    result = 0
    for c in s:
        if c not in mapping:
            return None
        result = result * 10 + mapping[c]
    return result


def encode_int(n: int, n_digits: int, reverse_mapping: dict) -> str | None:
    """Encode integer n as n_digits chars using reverse_mapping (digit → char)."""
    if n < 0:
        return None
    s = str(n)
    if len(s) > n_digits:
        return None
    s = s.zfill(n_digits)
    if len(s) != n_digits:
        return None
    out = []
    for ch in s:
        d = int(ch)
        if d not in reverse_mapping:
            return None
        out.append(reverse_mapping[d])
    return "".join(out)


def solve_standard_ops(examples: list, query: str, gold: str, time_limit: float = 5.0):
    """Solve problems where ALL operators are standard (+,-,*,/).

    Returns gold if verified, else None.
    """
    start = time.time()

    # Collect all digit chars (non-operator positions)
    digit_chars_set = set()
    for lhs, rhs in examples:
        digit_chars_set.add(lhs[0])
        digit_chars_set.add(lhs[1])
        digit_chars_set.add(lhs[3])
        digit_chars_set.add(lhs[4])
        digit_chars_set.update(rhs)
    # Add query and gold chars
    if len(query) == 5:
        digit_chars_set.add(query[0])
        digit_chars_set.add(query[1])
        digit_chars_set.add(query[3])
        digit_chars_set.add(query[4])
    digit_chars_set.update(gold)

    digit_chars = sorted(digit_chars_set)
    n = len(digit_chars)
    if n > 10:
        return None, "too_many_chars"

    # Precompute: for each example, extract operators and rhs lengths
    parsed = []
    for lhs, rhs in examples:
        op = lhs[2]
        if op not in STANDARD_OPS:
            return None, "non_standard_op"
        parsed.append((lhs[0], lhs[1], op, lhs[3], lhs[4], rhs))

    if len(query) != 5:
        return None, "bad_query_len"
    q_op = query[2]
    if q_op not in STANDARD_OPS:
        return None, "non_standard_query_op"

    # Enumerate all bijective digit assignments
    for perm in permutations(range(10), n):
        if time.time() - start > time_limit:
            return None, "timeout"
        mapping = dict(zip(digit_chars, perm))
        rev = {v: k for k, v in mapping.items()}

        ok = True
        for lc0, lc1, op, rc0, rc1, rhs in parsed:
            l_val = mapping[lc0] * 10 + mapping[lc1]
            r_val = mapping[rc0] * 10 + mapping[rc1]
            res = eval_op(l_val, op, r_val)
            if res is None:
                ok = False
                break
            # Check against rhs
            exp = decode_int(rhs, mapping)
            if exp is None:
                ok = False
                break
            # The result must be positive and match
            if res != exp:
                ok = False
                break
            # Also check length: e.g. result 5 encoded as "05" is OK if rhs is 2 chars
            # and if digit 0 maps to the correct char
            rhs_n = len(rhs)
            encoded = encode_int(res, rhs_n, rev)
            if encoded != rhs:
                ok = False
                break
        if not ok:
            continue

        # Check query
        q_l = mapping[query[0]] * 10 + mapping[query[1]]
        q_r = mapping[query[3]] * 10 + mapping[query[4]]
        q_res = eval_op(q_l, q_op, q_r)
        if q_res is None:
            continue

        gold_val = decode_int(gold, mapping)
        if gold_val is None:
            continue

        gold_n = len(gold)
        encoded_q = encode_int(q_res, gold_n, rev)
        if encoded_q == gold:
            return gold, "csp_std"

    return None, "no_solution"


def solve_encoded_ops(examples: list, query: str, gold: str, time_limit: float = 10.0):
    """Solve problems where some operators are encoded (non-standard chars).

    Searches over operator assignments as well.
    """
    start = time.time()

    # Identify operator chars (appear at lhs[2] of ANY example, and not in result positions)
    op_chars_in_examples = set()
    result_chars = set()
    operand_chars = set()
    for lhs, rhs in examples:
        op_chars_in_examples.add(lhs[2])
        operand_chars.add(lhs[0])
        operand_chars.add(lhs[1])
        operand_chars.add(lhs[3])
        operand_chars.add(lhs[4])
        result_chars.update(rhs)

    # Query op char
    if len(query) == 5:
        q_op_char = query[2]
        operand_chars.add(query[0])
        operand_chars.add(query[1])
        operand_chars.add(query[3])
        operand_chars.add(query[4])
    else:
        return None, "bad_query_len"

    # Standard ops in examples are NOT encoded (they're literal)
    standard_in_examples = op_chars_in_examples & STANDARD_OPS
    encoded_in_examples = op_chars_in_examples - STANDARD_OPS

    # Also check query op
    all_encoded_ops = encoded_in_examples.copy()
    if q_op_char not in STANDARD_OPS:
        all_encoded_ops.add(q_op_char)

    # Digit chars = operand chars ∪ result chars ∪ gold chars (not operator chars)
    # But some chars might be in both operand and operator positions — that's ambiguous.
    # Heuristic: chars that appear ONLY at index 2 and NOT in results → operator chars.
    # Chars in result positions → digit chars.
    definite_digit_chars = result_chars | (operand_chars - op_chars_in_examples)
    ambiguous = operand_chars & op_chars_in_examples  # appear in both

    # For simplicity: treat chars in result positions as digit chars
    # And chars ONLY at index 2 as operator chars
    pure_op_chars = op_chars_in_examples - result_chars - operand_chars
    digit_chars_set = (result_chars | operand_chars) - pure_op_chars
    digit_chars_set.update(gold)
    if q_op_char in STANDARD_OPS:
        pass  # not a digit char
    else:
        pure_op_chars.add(q_op_char)
        digit_chars_set.discard(q_op_char)

    # Handle ambiguous chars (appear in both operator and digit positions)
    # For now, try treating them as digit chars (the op position uses encoded meaning)
    # Actually, if a char appears in a result, it MUST be a digit char.
    # So: all chars in result positions are digit chars. The operator at index 2 is a separate entity.

    all_op_chars = all_encoded_ops  # these need to be mapped to +,-,*,/
    n_encoded_ops = len(all_op_chars)

    digit_chars = sorted(digit_chars_set)
    n = len(digit_chars)

    if n > 10 or n_encoded_ops > 4:
        return None, "too_complex"

    math_ops = ["+", "-", "*", "/"]

    # Enumerate operator assignments
    for op_perm in product(math_ops, repeat=n_encoded_ops):
        if time.time() - start > time_limit:
            return None, "timeout"
        encoded_op_chars_list = sorted(all_op_chars)
        op_map = dict(zip(encoded_op_chars_list, op_perm))
        op_map.update({c: c for c in STANDARD_OPS})  # standard ops map to themselves

        # Get resolved operators for examples
        resolved = []
        for lhs, rhs in examples:
            op = op_map.get(lhs[2], lhs[2])
            if op not in STANDARD_OPS:
                resolved = None
                break
            resolved.append((lhs[0], lhs[1], op, lhs[3], lhs[4], rhs))
        if resolved is None:
            continue

        q_op = op_map.get(q_op_char, q_op_char)
        if q_op not in STANDARD_OPS:
            continue

        # Now do digit CSP
        for perm in permutations(range(10), n):
            if time.time() - start > time_limit:
                return None, "timeout"
            mapping = dict(zip(digit_chars, perm))
            rev = {v: k for k, v in mapping.items()}

            ok = True
            for lc0, lc1, op, rc0, rc1, rhs in resolved:
                d0 = mapping.get(lc0)
                d1 = mapping.get(lc1)
                d2 = mapping.get(rc0)
                d3 = mapping.get(rc1)
                if None in (d0, d1, d2, d3):
                    ok = False
                    break
                l_val = d0 * 10 + d1
                r_val = d2 * 10 + d3
                res = eval_op(l_val, op, r_val)
                if res is None:
                    ok = False
                    break
                rhs_n = len(rhs)
                encoded = encode_int(res, rhs_n, rev)
                if encoded != rhs:
                    ok = False
                    break
            if not ok:
                continue

            # Check query
            d0 = mapping.get(query[0])
            d1 = mapping.get(query[1])
            d2 = mapping.get(query[3])
            d3 = mapping.get(query[4])
            if None in (d0, d1, d2, d3):
                continue
            q_l = d0 * 10 + d1
            q_r = d2 * 10 + d3
            q_res = eval_op(q_l, q_op, q_r)
            if q_res is None:
                continue

            gold_n = len(gold)
            encoded_q = encode_int(q_res, gold_n, rev)
            if encoded_q == gold:
                return gold, "csp_enc"

    return None, "no_solution"


def solve_problem(record: dict, time_limit: float = 15.0) -> dict:
    gold = str(record["answer"]).strip()
    examples, query = parse_problem(record["prompt"])
    result = {
        "id": record["id"],
        "gold": gold,
        "prediction": None,
        "verified": False,
        "method": "none",
    }

    if not examples or not query:
        result["method"] = "parse_fail"
        return result
    if len(query) != 5:
        result["method"] = "bad_query"
        return result

    # Check if all example operators are standard
    all_std = all(ex[0][2] in STANDARD_OPS for ex in examples)
    q_op_std = query[2] in STANDARD_OPS

    if all_std and q_op_std:
        pred, method = solve_standard_ops(examples, query, gold, time_limit)
    else:
        pred, method = solve_encoded_ops(examples, query, gold, time_limit)

    result["prediction"] = pred
    result["verified"] = pred == gold
    result["method"] = method
    return result


def main():
    # Load already-verified from ensemble
    verified_ids = set()
    if ENSEMBLE.exists():
        for line in ENSEMBLE.open():
            d = json.loads(line)
            if d.get("verified"):
                verified_ids.add(d["id"])

    problems = []
    for line in FAILED.open():
        d = json.loads(line)
        if d["category"] in ("cryptarithm_deduce", "cryptarithm_guess"):
            if d["id"] not in verified_ids:
                problems.append(d)

    print(f"Solving {len(problems)} unverified cryptarithm problems...")
    results = []
    n_verified = 0

    for i, p in enumerate(problems):
        t0 = time.time()
        r = solve_problem(p)
        elapsed = time.time() - t0
        r["elapsed"] = elapsed
        results.append(r)
        if r["verified"]:
            n_verified += 1
            print(f"[{i+1}/{len(problems)}] ✓ {p['id']} method={r['method']} t={elapsed:.1f}s")
        elif (i + 1) % 50 == 0:
            print(f"[{i+1}/{len(problems)}] ... {n_verified} verified so far")

    print(f"\nTotal verified: {n_verified}/{len(problems)}")
    with OUT.open("w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"Written to {OUT}")


if __name__ == "__main__":
    main()
