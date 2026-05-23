#!/usr/bin/env python3
"""
Analyze the 62 failing cryptarithm problems to discover what arithmetic
operations they use.  Tries an EXTENDED op set (37 existing + 17 new).

Pure analysis — does NOT modify any dataset or solver files.

Strategy:
- For each arith op group: enumerate all valid (L,R) assignments consistent with
  some (transform, op) pair via direct enumeration (iterate L,R 0..99).
- Build partial bijections for each (transform, op) combination per group.
- Cross-merge across groups to find globally consistent bijections.
- Check if gold answer is hit.

Usage:
  python3 analyze_failing_cryptarithms_v2.py
"""
from __future__ import annotations

import json
import math
import sys
from itertools import permutations
from pathlib import Path
from collections import defaultdict, Counter

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

SOLVER_DS = REPO / "dataset" / "solver_dataset.jsonl"
PROB_DIR = REPO / "dataset" / "problems"


# ── Extended op set ───────────────────────────────────────────────────────────

def _digit_sum(n: int) -> int:
    if n == 0:
        return 0
    return sum(int(d) for d in str(abs(n)))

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

EXISTING_OPS = {name for name, _ in EXTENDED_OPS[:37]}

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


# ── Core helpers ──────────────────────────────────────────────────────────────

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


def _merge(a: dict, b: dict) -> dict | None:
    """Merge two partial bijections; return None on conflict."""
    result = dict(a)
    inv = {v: k for k, v in a.items()}
    for sym, dig in b.items():
        if sym in result:
            if result[sym] != dig:
                return None
        else:
            if dig in inv:
                return None
            result[sym] = dig
            inv[dig] = sym
    return result


def _enum_partials(lv: str, rv: str, res: str, sign: str | None,
                   op_name: str, op_fn, rl: bool, rr: bool, rres: bool) -> list[dict]:
    """All valid partial bijections for one training example + one (transform, op)."""
    neg = bool(sign and res and res[0] == sign)
    rb = res[1:] if neg else res
    rlen = len(rb)
    partials = []

    for L in range(100):
        ld0, ld1 = (L % 10, L // 10) if rl else (L // 10, L % 10)
        if lv[0] == lv[1] and ld0 != ld1:
            continue
        for R in range(100):
            rd0, rd1 = (R % 10, R // 10) if rr else (R // 10, R % 10)
            if rv[0] == rv[1] and rd0 != rd1:
                continue

            raw = op_fn(L, R)
            if raw is None:
                continue
            if neg:
                if raw >= 0:
                    continue
                raw = abs(raw)
            elif raw < 0:
                continue

            raw_s = str(raw)
            if len(raw_s) > rlen:
                continue
            raw_s = raw_s.zfill(rlen)
            if rres:
                raw_s = raw_s[::-1]

            p: dict = {}
            conflict = False
            for sym, dig in ((lv[0], ld0), (lv[1], ld1), (rv[0], rd0), (rv[1], rd1)):
                if sym in p:
                    if p[sym] != dig:
                        conflict = True
                        break
                else:
                    p[sym] = dig
            if conflict:
                continue

            for sym, dc in zip(rb, raw_s):
                dig = int(dc)
                if sym in p:
                    if p[sym] != dig:
                        conflict = True
                        break
                else:
                    p[sym] = dig
            if conflict:
                continue

            if len(set(p.values())) != len(p):
                continue
            partials.append(p)

    return partials


def _build_entries(pairs: list, sign: str | None) -> list[tuple[tuple, dict]]:
    """Enumerate all valid (cfg, partial-bijection) pairs for one operator."""
    entries = []
    for rl, rr, rres in _TRANSFORMS:
        for op_name, op_fn in EXTENDED_OPS:
            candidates: list[dict] = [{}]
            failed = False
            for lv, rv, res in pairs:
                ex_parts = _enum_partials(lv, rv, res, sign, op_name, op_fn, rl, rr, rres)
                if not ex_parts:
                    failed = True
                    break
                new_cands: list[dict] = []
                seen: set = set()
                for existing in candidates:
                    for partial in ex_parts:
                        merged = _merge(existing, partial)
                        if merged is not None:
                            key = tuple(sorted(merged.items()))
                            if key not in seen:
                                seen.add(key)
                                new_cands.append(merged)
                if not new_cands:
                    failed = True
                    break
                candidates = new_cands
            if not failed:
                cfg = (rl, rr, rres, op_name)
                for cand in candidates:
                    entries.append((cfg, cand))
    return entries


_MAX_GLOBAL = 2000  # cap global candidate list


def _cross_merge(arith_by_op: dict, sign_chars: dict, q_op: str
                 ) -> list[tuple[dict, dict]]:
    """
    Per-operator enumeration + cross-merge.
    Returns list of (op_cfgs, bijection).
    """
    op_entries: dict = {}
    for op, pairs in arith_by_op.items():
        sign = sign_chars.get(op)
        entries = _build_entries(pairs, sign)
        if not entries:
            if op == q_op:
                return []
            continue  # skip unknown op
        op_entries[op] = entries

    if not op_entries:
        return []

    ops = sorted(op_entries.keys(), key=lambda op: len(op_entries[op]))

    def _run_merge(ops_list):
        global_cands: list[tuple[dict, dict]] = [
            ({ops_list[0]: cfg}, bij) for cfg, bij in op_entries[ops_list[0]]
        ]
        for op in ops_list[1:]:
            new_entries = op_entries[op]
            shared = sorted(
                {s for _, bij in global_cands for s in bij}
                & {s for _, p in new_entries for s in p}
            )
            idx: dict = {}
            for j, (cfg2, p2) in enumerate(new_entries):
                k = tuple(p2.get(s) for s in shared)
                idx.setdefault(k, []).append(j)

            new_global: list[tuple[dict, dict]] = []
            seen_bij: set = set()
            for op_cfgs, bijection in global_cands:
                k = tuple(bijection.get(s) for s in shared)
                for j in idx.get(k, []):
                    cfg2, p2 = new_entries[j]
                    merged = _merge(bijection, p2)
                    if merged is not None:
                        bk = tuple(sorted(merged.items()))
                        if q_op in op_cfgs:
                            key = (bk, op_cfgs[q_op])
                        elif op == q_op:
                            key = (bk, cfg2)
                        else:
                            key = bk
                        if key not in seen_bij:
                            seen_bij.add(key)
                            new_cfgs = dict(op_cfgs)
                            new_cfgs[op] = cfg2
                            new_global.append((new_cfgs, merged))
                            if len(new_global) >= _MAX_GLOBAL:
                                break
                if len(new_global) >= _MAX_GLOBAL:
                    break

            global_cands = new_global
            if not global_cands:
                return [], op
        return global_cands, None

    global_cands, failed_op = _run_merge(ops)
    if global_cands:
        return global_cands

    # Retry excluding failed op
    if failed_op is not None and failed_op != q_op:
        retry_ops = [op for op in ops if op != failed_op]
        if retry_ops:
            cands, _ = _run_merge(retry_ops)
            if cands:
                return cands
        for exclude_op in ops:
            if exclude_op == q_op or exclude_op == failed_op:
                continue
            retry_ops2 = [op for op in ops if op != exclude_op]
            if retry_ops2:
                cands, _ = _run_merge(retry_ops2)
                if cands:
                    return cands

    return []


def _extend_bijection(sol: dict, syms: str):
    """Yield extensions of sol assigning all unassigned chars in syms."""
    unseen = list(dict.fromkeys(c for c in syms if c not in sol))
    if not unseen:
        yield sol
        return
    if len(unseen) > 3:
        return
    used = set(sol.values())
    for combo in permutations([d for d in range(10) if d not in used], len(unseen)):
        ext = dict(sol)
        for sym, dig in zip(unseen, combo):
            ext[sym] = dig
        yield ext


def _check_gold(q_lv: str, q_rv: str, gold: str, op_cfgs: dict, bij: dict,
                sign_chars: dict, q_op: str) -> bool:
    """Check if we can reproduce gold from bijection + op_cfg."""
    if q_op not in op_cfgs:
        return False

    rl, rr, rres, op_name = op_cfgs[q_op]
    op_fn = dict(EXTENDED_OPS)[op_name]
    q_sign = sign_chars.get(q_op)

    extend_syms = q_lv + q_rv + gold
    for ext in _extend_bijection(bij, extend_syms):
        ext_inv = {v: k for k, v in ext.items()}
        lv_v = _dec(q_lv, ext, rl)
        rv_v = _dec(q_rv, ext, rr)
        if lv_v is None or rv_v is None:
            continue
        raw = op_fn(lv_v, rv_v)
        if raw is None:
            continue
        for rlen in range(1, 6):
            out = _enc(raw, ext_inv, rlen, rres, q_sign)
            if out is not None and out == gold:
                return True
            if q_op != q_sign:
                out = _enc(raw, ext_inv, rlen, rres, q_op)
                if out is not None and out == gold:
                    return True
    return False


def analyze_problem(pid: str) -> dict:
    """Analyze a single failing problem."""
    prob_path = PROB_DIR / f"{pid}.jsonl"
    prob = json.loads(prob_path.read_text())

    examples = prob["examples"]
    question = str(prob["question"])
    gold = str(prob["answer"])

    q_lv, q_op, q_rv = question[0:2], question[2], question[3:5]

    # Parse training examples
    by_op: dict = {}
    for e in examples:
        iv, ov = str(e["input_value"]), str(e["output_value"])
        if len(iv) == 5:
            op = iv[2]
            by_op.setdefault(op, []).append((iv[0:2], iv[3:5], ov))

    # Detect concat ops
    concat_dirs: dict = {}
    for op, pairs in by_op.items():
        if all(ov == lv + rv for lv, rv, ov in pairs):
            concat_dirs[op] = "fwd"
        elif all(ov == rv + lv and lv != rv for lv, rv, ov in pairs):
            concat_dirs[op] = "rev"

    # Concat fast path
    if q_op in concat_dirs:
        ans = (q_lv + q_rv) if concat_dirs[q_op] == "fwd" else (q_rv + q_lv)
        return {
            "id": pid, "found": True, "gold_match": (ans == gold),
            "is_concat": True, "train_ops": {}, "q_op_name": None,
            "new_ops": [], "question": question, "gold": gold,
        }

    arith_by_op = {op: ps for op, ps in by_op.items() if op not in concat_dirs}

    # Detect sign chars
    operand_chars: set = set()
    for op, pairs in arith_by_op.items():
        for lv, rv, _ in pairs:
            operand_chars.update(lv + rv)

    sign_chars: dict = {}
    for op, pairs in arith_by_op.items():
        if op in operand_chars:
            continue
        for lv, rv, res in pairs:
            if res and res[0] == op:
                sign_chars[op] = op
                break

    # All digit chars
    all_digit_chars: set = set(q_lv + q_rv)
    for op, pairs in arith_by_op.items():
        sign = sign_chars.get(op)
        for lv, rv, res in pairs:
            body = res[1:] if (sign and res and res[0] == sign) else res
            all_digit_chars.update(lv + rv + body)

    if len(all_digit_chars) > 10:
        return {"id": pid, "found": False, "reason": "too_many_chars",
                "question": question, "gold": gold}

    # Run cross-merge
    global_cands = _cross_merge(arith_by_op, sign_chars, q_op)

    if not global_cands:
        return {"id": pid, "found": False, "reason": "no_candidates",
                "question": question, "gold": gold}

    # Try to find gold match
    gold_match = False
    best_op_cfgs = None
    for op_cfgs, bij in global_cands:
        if _check_gold(q_lv, q_rv, gold, op_cfgs, bij, sign_chars, q_op):
            gold_match = True
            best_op_cfgs = op_cfgs
            break

    # Use first candidate if no gold match
    if best_op_cfgs is None:
        best_op_cfgs = global_cands[0][0]

    train_ops = {op: cfg[3] for op, cfg in best_op_cfgs.items() if op != q_op}
    q_op_name = best_op_cfgs[q_op][3] if q_op in best_op_cfgs else None

    all_ops_used = set(best_op_cfgs[op][3] for op in best_op_cfgs)
    new_ops = sorted(all_ops_used - EXISTING_OPS)

    return {
        "id": pid, "found": True, "gold_match": gold_match,
        "is_concat": False,
        "train_ops": train_ops, "q_op_name": q_op_name,
        "new_ops": new_ops,
        "question": question, "gold": gold,
        "n_cands": len(global_cands),
    }


def main():
    records = [json.loads(l) for l in SOLVER_DS.read_text().splitlines() if l.strip()]
    failing = [r for r in records
               if r.get("category", "").startswith("cryptarithm")
               and not r.get("verified", True)]

    print(f"Analyzing {len(failing)} failing cryptarithm problems...\n")

    found_count = 0
    gold_match_count = 0
    not_found_count = 0
    op_distribution: dict[str, int] = defaultdict(int)
    new_op_problems: list = []
    no_bijection_problems: list = []
    all_results: list = []

    for i, rec in enumerate(failing, 1):
        pid = rec["id"]
        print(f"[{i:2d}/{len(failing)}] {pid}: ", end="", flush=True)

        try:
            res = analyze_problem(pid)
        except Exception as e:
            import traceback
            print(f"ERROR: {e}")
            traceback.print_exc()
            no_bijection_problems.append({"id": pid, "error": str(e)})
            not_found_count += 1
            all_results.append({"id": pid, "found": False, "error": str(e)})
            continue

        all_results.append(res)

        if not res["found"]:
            reason = res.get("reason", "unknown")
            print(f"NO BIJECTION [{reason}]")
            not_found_count += 1
            no_bijection_problems.append(res)
            continue

        found_count += 1

        if res.get("is_concat"):
            print(f"CONCAT  gold={res['gold_match']}")
            if res["gold_match"]:
                gold_match_count += 1
            continue

        gold_match = res["gold_match"]
        if gold_match:
            gold_match_count += 1

        train_ops = res["train_ops"]
        q_op_name = res["q_op_name"]
        new_ops = res["new_ops"]
        n_cands = res.get("n_cands", "?")

        for op_cfg_name in list(train_ops.values()) + ([q_op_name] if q_op_name else []):
            op_distribution[op_cfg_name] += 1

        status = "GOLD_OK" if gold_match else "GOLD_MISS"
        new_flag = f" NEW={new_ops}" if new_ops else ""
        q_flag = f" q_op={q_op_name}" if q_op_name else ""
        cands_flag = f" cands={n_cands}"
        print(f"{status}  train={dict(train_ops)}{q_flag}{new_flag}{cands_flag}")

        if new_ops:
            new_op_problems.append(res)

    print(f"\n{'='*70}")
    print(f"SUMMARY")
    print(f"{'='*70}")
    print(f"Total failing:      {len(failing)}")
    print(f"Bijection found:    {found_count}  ({gold_match_count} gold match, {found_count - gold_match_count} gold miss)")
    print(f"No bijection found: {not_found_count}")

    print(f"\n{'='*70}")
    print(f"OP DISTRIBUTION (frequency of each op across found problems)")
    print(f"{'='*70}")
    for op_name, count in sorted(op_distribution.items(), key=lambda x: -x[1]):
        tag = " [NEW]" if op_name not in EXISTING_OPS else ""
        print(f"  {op_name:35s}: {count}{tag}")

    if new_op_problems:
        print(f"\n{'='*70}")
        print(f"PROBLEMS USING NEW OPS ({len(new_op_problems)} problems)")
        print(f"{'='*70}")
        new_op_dist: dict[str, int] = defaultdict(int)
        for p in new_op_problems:
            print(f"  {p['id']}: new_ops={p['new_ops']}  q_op={p['q_op_name']}  gold={p['gold_match']}")
            for op in p["new_ops"]:
                new_op_dist[op] += 1
        print(f"\nNew op breakdown:")
        for op, cnt in sorted(new_op_dist.items(), key=lambda x: -x[1]):
            print(f"  {op:35s}: {cnt}")

    if no_bijection_problems:
        print(f"\n{'='*70}")
        print(f"PROBLEMS WITH NO VALID BIJECTION ({len(no_bijection_problems)})")
        print(f"{'='*70}")
        for p in no_bijection_problems:
            print(f"  {p['id']}  reason={p.get('reason','?')}")

    # Write full results to JSON for later analysis
    out_path = REPO / "tmp_work" / "failing_crypto_analysis.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_results, indent=2, ensure_ascii=False))
    print(f"\nFull results written to {out_path}")


if __name__ == "__main__":
    main()
