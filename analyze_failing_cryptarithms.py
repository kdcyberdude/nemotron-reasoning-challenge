#!/usr/bin/env python3
"""
Analyze the 62 failing cryptarithm problems to discover what arithmetic
operations they use.  Tries an EXTENDED op set (37 existing + 17 new).

Pure analysis — does NOT modify any dataset or solver files.

Usage:
  python3 analyze_failing_cryptarithms.py
"""
from __future__ import annotations

import json
import math
import sys
from itertools import permutations
from pathlib import Path
from collections import defaultdict

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

SOLVER_DS = REPO / "dataset" / "solver_dataset.jsonl"
PROB_DIR = REPO / "dataset" / "problems"


# ── Extended op set ───────────────────────────────────────────────────────────

def _digit_sum(n: int) -> int:
    return sum(int(d) for d in str(abs(n))) if n != 0 else 0

EXTENDED_OPS: list[tuple[str, object]] = [
    # Original 37 ops
    ("add",           lambda a, b: a + b),
    ("sub",           lambda a, b: a - b),
    ("abs_diff",      lambda a, b: abs(a - b)),
    ("mul",           lambda a, b: a * b),
    ("xor",           lambda a, b: a ^ b),
    ("dbl_sum",       lambda a, b: 2 * (a + b)),
    ("concat_ab",     lambda a, b: int(f"{a}{b}") if a >= 0 and b >= 0 else None),
    ("concat_ba",     lambda a, b: int(f"{b}{a}") if a >= 0 and b >= 0 else None),
    ("rev_a_cat_b",   lambda a, b: int(f"{int(str(a)[::-1])}{b}") if a >= 0 and b >= 0 else None),
    ("a_cat_rev_b",   lambda a, b: int(f"{a}{int(str(b)[::-1])}") if a >= 0 and b >= 0 else None),
    ("rev_sum",       lambda a, b: int(str(a + b)[::-1]) if a + b >= 0 else None),
    ("first_dig_diff",lambda a, b: abs(int(str(a)[0]) - int(str(b)[0])) if a > 0 and b > 0 else None),
    ("cross_mul",     lambda a, b: (a // 10) * (b // 10) + (a % 10) * (b % 10)),
    ("cross_mul_r",   lambda a, b: (a // 10) * (b % 10) + (a % 10) * (b // 10)),
    ("dig_add_m10",   lambda a, b: ((a // 10 + b // 10) % 10) * 10 + (a % 10 + b % 10) % 10),
    ("dig_sub_m10",   lambda a, b: ((a // 10 - b // 10) % 10) * 10 + (a % 10 - b % 10) % 10),
    ("dig_abs_diff",  lambda a, b: abs(a // 10 - b // 10) * 10 + abs(a % 10 - b % 10)),
    ("dig_sum_sum",   lambda a, b: (a // 10 + a % 10) + (b // 10 + b % 10)),
    ("dig_sum_diff",  lambda a, b: (a // 10 + a % 10) - (b // 10 + b % 10)),
    ("dig_prod_sum",  lambda a, b: (a // 10) * (a % 10) + (b // 10) * (b % 10)),
    ("dig_prod_diff", lambda a, b: (a // 10) * (a % 10) - (b // 10) * (b % 10)),
    ("det",           lambda a, b: (a // 10) * (b % 10) - (a % 10) * (b // 10)),
    ("abs_det",       lambda a, b: abs((a // 10) * (b % 10) - (a % 10) * (b // 10))),
    ("mod",           lambda a, b: a % b if b != 0 else None),
    ("floordiv",      lambda a, b: a // b if b != 0 else None),
    ("b_minus_a",     lambda a, b: b - a),
    ("bitwise_or",    lambda a, b: a | b),
    ("dig_xor",       lambda a, b: (a//10 ^ b//10)*10 + (a%10 ^ b%10)),
    ("dig_or",        lambda a, b: (a//10 | b//10)*10 + (a%10 | b%10)),
    ("prod_digits",   lambda a, b: (a//10)*(a%10)*(b//10)*(b%10)),
    ("pow2_b",        lambda a, b: b * b),
    ("pow2_a",        lambda a, b: a * a),
    ("bitwise_and",   lambda a, b: a & b),
    ("avg_floor",     lambda a, b: (a + b) // 2),
    ("b_mod_a",       lambda a, b: b % a if a != 0 else None),
    ("dig_and",       lambda a, b: (a//10 & b//10)*10 + (a%10 & b%10)),
    ("gcd",           lambda a, b: math.gcd(a, b)),
    # New extended ops
    ("min",           lambda a, b: min(a, b)),
    ("max",           lambda a, b: max(a, b)),
    ("lcm",           lambda a, b: a * b // math.gcd(a, b) if math.gcd(a, b) != 0 else None),
    ("a_times10_plus_b", lambda a, b: a * 10 + b),
    ("b_times10_plus_a", lambda a, b: b * 10 + a),
    ("a_plus_b_times10", lambda a, b: a + b * 10),
    ("sum_digs_sum",  lambda a, b: _digit_sum(a + b)),
    ("sum_digs_mul",  lambda a, b: _digit_sum(a * b)),
    ("add_1",         lambda a, b: a + b + 1),
    ("sub_1",         lambda a, b: a + b - 1),
    ("a_sub_b_plus1", lambda a, b: a - b + 1),
    ("b_sub_a_plus1", lambda a, b: b - a + 1),
    ("mul_a_b10",     lambda a, b: a * (b // 10)),
    ("mul_a10_b",     lambda a, b: (a // 10) * b),
    ("tens_a_plus_units_b", lambda a, b: (a // 10) * 10 + (b % 10)),
    ("rev_concat_ab", lambda a, b: int(f"{a}{b}"[::-1]) if a >= 0 and b >= 0 else None),
    ("rev_concat_ba", lambda a, b: int(f"{b}{a}"[::-1]) if a >= 0 and b >= 0 else None),
]

# Transforms: (rev_left, rev_right, rev_result)
_TRANSFORMS = [
    (False, False, False),
    (False, False, True),
    (True,  False, False),
    (True,  False, True),
    (False, True,  False),
    (False, True,  True),
    (True,  True,  False),
    (True,  True,  True),
]


# ── Decode / encode helpers ───────────────────────────────────────────────────

def _dec(s: str, mapping: dict, rev: bool) -> int | None:
    try:
        ds = [mapping[c] for c in s]
    except KeyError:
        return None
    if rev:
        ds = ds[::-1]
    return ds[0] * 10 + ds[1]


def _enc(v: int | None, inv: dict, length: int, rev: bool,
         sign: str | None = None) -> str | None:
    if v is None:
        return None
    if v < 0:
        if sign and length > 1:
            pos = _enc(abs(v), inv, length - 1, rev)
            if pos is not None:
                return sign + pos
        return None
    s = str(v)
    if len(s) > length:
        return None
    s = s.zfill(length)
    if rev:
        s = s[::-1]
    try:
        return "".join(inv[int(d)] for d in s)
    except KeyError:
        return None


# ── Bijection search via backtracking ─────────────────────────────────────────

class Found(Exception):
    pass


def _check_group(examples_decoded: list[tuple[int, int, str, int]],
                 inv: dict) -> str | None:
    """
    Given list of (L, R, result_cipher, result_len) decoded examples for ONE op group,
    find which (transform, op) is consistent with ALL of them.

    Returns op_name if found, else None.
    Returns a tuple (transform, op_name) if found.
    """
    # examples_decoded: list of (L_raw, R_raw, result_cipher_body, result_len)
    # We need to try each (transform, op) and check consistency

    # For each op and transform we need to re-decode L and R with the transform
    # then check result
    # But we're passed already-decoded L, R under some transform -- this won't work
    # We need the original cipher strings instead
    return None  # handled differently below


def _find_op_for_group(pairs: list[tuple[str, str, str]], mapping: dict, inv: dict,
                       sign: str | None = None) -> tuple | None:
    """
    Given pairs of (lv_cipher, rv_cipher, result_cipher) for one op group,
    and a full bijection mapping cipher→digit, find any (rl, rr, rres, op_name)
    that is consistent with ALL pairs.

    Returns (rl, rr, rres, op_name) or None.
    """
    for rl, rr, rres in _TRANSFORMS:
        for op_name, op_fn in EXTENDED_OPS:
            ok = True
            for lv_c, rv_c, res_c in pairs:
                # decode operands
                lv_v = _dec(lv_c, mapping, rl)
                rv_v = _dec(rv_c, mapping, rr)
                if lv_v is None or rv_v is None:
                    ok = False
                    break

                # apply op
                raw = op_fn(lv_v, rv_v)
                if raw is None:
                    ok = False
                    break

                # check if result encodes correctly
                # strip sign from res_c if needed
                neg = bool(sign and res_c and res_c[0] == sign)
                body = res_c[1:] if neg else res_c
                rlen = len(body)

                if neg:
                    # Result should be negative
                    if raw >= 0:
                        ok = False
                        break
                    raw_check = abs(raw)
                else:
                    if raw < 0:
                        ok = False
                        break
                    raw_check = raw

                # encode result
                raw_s = str(raw_check)
                if len(raw_s) > rlen:
                    ok = False
                    break
                raw_s = raw_s.zfill(rlen)
                if rres:
                    raw_s = raw_s[::-1]

                # check each result char
                conflict = False
                for sym, dc in zip(body, raw_s):
                    expected_digit = int(dc)
                    if sym not in mapping:
                        ok = False
                        break
                    if mapping[sym] != expected_digit:
                        conflict = True
                        break
                if conflict or not ok:
                    ok = False
                    break

            if ok:
                return (rl, rr, rres, op_name)

    return None


def _check_gold(q_lv: str, q_rv: str, gold: str, mapping: dict, inv: dict,
                rl: bool, rr: bool, rres: bool, op_name: str,
                sign: str | None = None) -> bool:
    """Check if applying the op/transform to q with bijection gives gold."""
    op_fn = dict(EXTENDED_OPS)[op_name]

    lv_v = _dec(q_lv, mapping, rl)
    rv_v = _dec(q_rv, mapping, rr)
    if lv_v is None or rv_v is None:
        return False

    raw = op_fn(lv_v, rv_v)
    if raw is None:
        return False

    # Try all lengths
    for rlen in range(1, 5):
        out = _enc(raw, inv, rlen, rres, sign)
        if out is not None and out == gold:
            return True
        # also try op-as-sign for negative results
        if raw < 0:
            for sign_char in [q_lv[0], q_rv[0]]:  # won't matter
                pass
    return False


def _search_bijection(examples: list, question: str, gold: str) -> dict | None:
    """
    Brute-force backtracking search for a bijection.

    Returns a result dict with:
      - bijection: dict cipher→digit
      - op_cfg: dict op_char→(rl, rr, rres, op_name)
      - gold_match: bool — does the bijection correctly predict gold?
      - train_ops: dict op_char→op_name (op used for each operator in training)
      - q_op: str
      - q_op_cfg: tuple (rl, rr, rres, op_name) for question op, or None
    """
    q_lv, q_op, q_rv = question[0:2], question[2], question[3:5]

    # Parse training examples into groups by operator
    by_op: dict = {}
    for e in examples:
        iv, ov = str(e["input_value"]), str(e["output_value"])
        if len(iv) == 5:
            op = iv[2]
            by_op.setdefault(op, []).append((iv[0:2], iv[3:5], ov))

    # Detect concat ops (these don't need bijection)
    concat_dirs: dict = {}
    for op, pairs in by_op.items():
        if all(ov == lv + rv for lv, rv, ov in pairs):
            concat_dirs[op] = "fwd"
        elif all(ov == rv + lv and lv != rv for lv, rv, ov in pairs):
            concat_dirs[op] = "rev"

    # Arithmetic ops only
    arith_by_op = {op: ps for op, ps in by_op.items() if op not in concat_dirs}

    if not arith_by_op and q_op in concat_dirs:
        # Concat only
        return {
            "bijection": {}, "op_cfg": {}, "gold_match": True,
            "train_ops": {}, "q_op": q_op, "q_op_cfg": None,
            "concat_dirs": concat_dirs, "is_concat": True,
        }

    # Collect all cipher chars that appear as operands or results in arithmetic ops
    operand_chars: set = set()
    for op, pairs in arith_by_op.items():
        for lv, rv, res in pairs:
            operand_chars.update(lv + rv)

    # Detect sign chars
    sign_chars: dict = {}
    for op, pairs in arith_by_op.items():
        if op in operand_chars:
            continue
        for lv, rv, res in pairs:
            if res and res[0] == op:
                sign_chars[op] = op
                break

    # Collect all digit-position chars (operands + result bodies)
    all_digit_chars: set = set(q_lv + q_rv)
    for op, pairs in arith_by_op.items():
        sign = sign_chars.get(op)
        for lv, rv, res in pairs:
            body = res[1:] if (sign and res and res[0] == sign) else res
            all_digit_chars.update(lv + rv + body)

    if len(all_digit_chars) > 10:
        return None  # Cannot solve — too many unique chars

    # Also include gold chars (except sign chars)
    all_op_chars = set(by_op.keys()) | set(concat_dirs.keys()) | {q_op}
    gold_body = gold
    if gold and gold[0] in all_op_chars:
        gold_body = gold[1:]
    elif gold and len(gold) > 1 and gold[-1] in all_op_chars:
        gold_body = gold[:-1]
    all_digit_chars.update(gold_body)

    if len(all_digit_chars) > 10:
        return None

    # Order chars by frequency for better pruning
    from collections import Counter
    freq: Counter = Counter()
    for op, pairs in arith_by_op.items():
        sign = sign_chars.get(op)
        for lv, rv, res in pairs:
            body = res[1:] if (sign and res and res[0] == sign) else res
            freq.update(lv + rv + body)
    freq.update(q_lv + q_rv)
    freq.update(gold_body)

    value_chars = sorted(all_digit_chars, key=lambda c: -freq[c])

    # For each arith op group, precompute which chars must be in mapping
    # to evaluate the group
    group_required: dict = {}
    for op, pairs in arith_by_op.items():
        sign = sign_chars.get(op)
        req = set()
        for lv, rv, res in pairs:
            body = res[1:] if (sign and res and res[0] == sign) else res
            req.update(lv + rv + body)
        group_required[op] = req

    # Backtracking search
    found_results = []

    def _bt(mapping: dict, inv: dict, used: set, op_cfg: dict) -> None:
        if len(found_results) > 0:
            return  # Found one — stop

        unassigned = [c for c in value_chars if c not in mapping]

        if not unassigned:
            # All chars assigned — check if all arith op groups are consistent
            local_op_cfg = {}
            for op, pairs in arith_by_op.items():
                sign = sign_chars.get(op)
                cfg = _find_op_for_group(pairs, mapping, inv, sign)
                if cfg is None:
                    return  # No op found for this group
                local_op_cfg[op] = cfg

            # Check question
            q_op_cfg = local_op_cfg.get(q_op)
            gold_match = False
            if q_op_cfg is not None:
                rl, rr, rres, op_name = q_op_cfg
                sign = sign_chars.get(q_op)
                gold_match = _check_gold(q_lv, q_rv, gold, mapping, inv,
                                         rl, rr, rres, op_name, sign)

            found_results.append({
                "bijection": dict(mapping),
                "op_cfg": local_op_cfg,
                "gold_match": gold_match,
                "train_ops": {op: cfg[3] for op, cfg in local_op_cfg.items()},
                "q_op": q_op,
                "q_op_cfg": q_op_cfg,
                "concat_dirs": concat_dirs,
                "is_concat": False,
                "sign_chars": sign_chars,
            })
            return

        char = unassigned[0]

        for digit in range(10):
            if digit in used:
                continue

            mapping[char] = digit
            inv[digit] = char
            used.add(digit)

            # Partial consistency check: for each group where all required chars
            # are now assigned, verify there's at least one consistent op+transform
            pruned = False
            for op, pairs in arith_by_op.items():
                if op_cfg.get(op) is not None:
                    # Already committed — verify
                    cfg = op_cfg[op]
                    sign = sign_chars.get(op)
                    rl, rr, rres, op_name = cfg
                    op_fn = dict(EXTENDED_OPS)[op_name]
                    for lv_c, rv_c, res_c in pairs:
                        if not all(c in mapping for c in lv_c + rv_c):
                            continue  # incomplete — skip
                        neg = bool(sign and res_c and res_c[0] == sign)
                        body = res_c[1:] if neg else res_c
                        if not all(c in mapping for c in body):
                            continue  # incomplete result — skip partial check
                        lv_v = _dec(lv_c, mapping, rl)
                        rv_v = _dec(rv_c, mapping, rr)
                        if lv_v is None or rv_v is None:
                            pruned = True
                            break
                        raw = op_fn(lv_v, rv_v)
                        if raw is None:
                            pruned = True
                            break
                        if neg:
                            if raw >= 0:
                                pruned = True
                                break
                            raw_check = abs(raw)
                        else:
                            if raw < 0:
                                pruned = True
                                break
                            raw_check = raw
                        raw_s = str(raw_check).zfill(len(body))
                        if len(raw_s) > len(body):
                            pruned = True
                            break
                        if rres:
                            raw_s = raw_s[::-1]
                        for sym, dc in zip(body, raw_s):
                            if mapping.get(sym) != int(dc):
                                pruned = True
                                break
                        if pruned:
                            break
                    if pruned:
                        break
                    continue

                # Not yet committed — check if any valid op still exists for this group
                # but only if all required chars are assigned
                req = group_required[op]
                if not req.issubset(mapping):
                    continue  # not all chars assigned for this group — skip check

                sign = sign_chars.get(op)
                cfg = _find_op_for_group(pairs, mapping, inv, sign)
                if cfg is None:
                    pruned = True
                    break
                # Pre-commit this op so we don't search it again deeper
                op_cfg[op] = cfg

            if not pruned:
                _bt(mapping, inv, used, op_cfg)

            # Undo pre-committed ops
            for op in list(op_cfg.keys()):
                if op not in []:  # we'll clear all dynamic commits
                    pass
            # Actually we need to undo op_cfg commitments made at this level
            # Re-run simpler: just don't pre-commit
            op_cfg.clear()  # clear all (will be re-derived at leaf)

            del mapping[char]
            del inv[digit]
            used.discard(digit)

            if found_results:
                return

    _bt({}, {}, set(), {})

    if found_results:
        return found_results[0]
    return None


def analyze_problem(pid: str) -> dict:
    """Analyze a single failing problem."""
    prob_path = PROB_DIR / f"{pid}.jsonl"
    prob = json.loads(prob_path.read_text())

    examples = prob["examples"]
    question = str(prob["question"])
    gold = str(prob["answer"])

    result = _search_bijection(examples, question, gold)

    return {
        "id": pid,
        "question": question,
        "gold": gold,
        "found": result is not None,
        "result": result,
    }


def main():
    # Load failing cryptarithm problems
    records = [json.loads(l) for l in SOLVER_DS.read_text().splitlines() if l.strip()]
    failing = [r for r in records
               if r.get("category", "").startswith("cryptarithm")
               and not r.get("verified", True)]

    print(f"Analyzing {len(failing)} failing cryptarithm problems...\n")

    # Analysis results
    found_count = 0
    gold_match_count = 0
    not_found_count = 0
    concat_only_count = 0

    op_distribution: dict[str, int] = defaultdict(int)  # op_name → count of problems
    new_op_problems: list = []  # problems needing new ops
    existing_op_problems: list = []  # problems using existing ops
    failed_problems: list = []  # problems where no bijection found

    EXISTING_OPS = {name for name, _ in EXTENDED_OPS[:37]}  # original 37

    for i, rec in enumerate(failing, 1):
        pid = rec["id"]
        print(f"[{i:2d}/{len(failing)}] {pid}: ", end="", flush=True)

        try:
            res = analyze_problem(pid)
        except Exception as e:
            print(f"ERROR: {e}")
            failed_problems.append({"id": pid, "error": str(e)})
            not_found_count += 1
            continue

        if not res["found"]:
            print("NO BIJECTION FOUND")
            not_found_count += 1
            failed_problems.append({"id": pid, "result": None})
            continue

        found_count += 1
        result = res["result"]

        if result.get("is_concat"):
            concat_only_count += 1
            print(f"CONCAT  gold_match=True")
            gold_match_count += 1
            continue

        # Get the ops used
        train_ops = result.get("train_ops", {})
        q_op = result.get("q_op", "")
        q_op_cfg = result.get("q_op_cfg")
        gold_match = result.get("gold_match", False)

        if gold_match:
            gold_match_count += 1

        # All ops involved (training ops for each operator char)
        all_ops_used = set(train_ops.values())
        if q_op_cfg:
            all_ops_used.add(q_op_cfg[3])

        # Which ops are new?
        new_ops = all_ops_used - EXISTING_OPS
        q_op_name = q_op_cfg[3] if q_op_cfg else None

        for op_name in all_ops_used:
            op_distribution[op_name] += 1

        status = "GOLD_OK" if gold_match else "GOLD_MISS"
        new_flag = f" NEW_OPS={new_ops}" if new_ops else ""
        q_op_flag = f" q_op={q_op_name}" if q_op_name else ""
        print(f"{status}  train_ops={dict(train_ops)}{q_op_flag}{new_flag}")

        if new_ops:
            new_op_problems.append({
                "id": pid, "new_ops": sorted(new_ops),
                "train_ops": train_ops, "q_op_name": q_op_name,
                "gold_match": gold_match
            })
        else:
            existing_op_problems.append({
                "id": pid, "train_ops": train_ops, "q_op_name": q_op_name,
                "gold_match": gold_match
            })

    print(f"\n{'='*70}")
    print(f"SUMMARY")
    print(f"{'='*70}")
    print(f"Total failing:      {len(failing)}")
    print(f"Bijection found:    {found_count}")
    print(f"  Gold answer match: {gold_match_count}")
    print(f"  Gold answer miss:  {found_count - gold_match_count}")
    print(f"  Concat only:       {concat_only_count}")
    print(f"No bijection found: {not_found_count}")

    print(f"\n{'='*70}")
    print(f"OP DISTRIBUTION (across all ops used in found problems)")
    print(f"{'='*70}")
    for op_name, count in sorted(op_distribution.items(), key=lambda x: -x[1]):
        tag = " [NEW]" if op_name not in EXISTING_OPS else ""
        print(f"  {op_name:30s}: {count}{tag}")

    if new_op_problems:
        print(f"\n{'='*70}")
        print(f"PROBLEMS REQUIRING NEW OPS ({len(new_op_problems)} problems)")
        print(f"{'='*70}")
        new_op_dist: dict[str, int] = defaultdict(int)
        for p in new_op_problems:
            print(f"  {p['id']}: new_ops={p['new_ops']}  q_op={p['q_op_name']}  gold={p['gold_match']}")
            for op in p["new_ops"]:
                new_op_dist[op] += 1
        print(f"\nNew op distribution:")
        for op, cnt in sorted(new_op_dist.items(), key=lambda x: -x[1]):
            print(f"  {op:30s}: {cnt}")

    if failed_problems:
        print(f"\n{'='*70}")
        print(f"PROBLEMS WITH NO VALID BIJECTION ({len(failed_problems)} problems)")
        print(f"{'='*70}")
        for p in failed_problems:
            print(f"  {p['id']}")


if __name__ == "__main__":
    main()
