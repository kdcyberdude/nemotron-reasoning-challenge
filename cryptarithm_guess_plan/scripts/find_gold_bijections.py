"""Step 1: For each puzzle, enumerate ALL gold-matching (rule, bijection, qsem) triples.

Two-phase strategy:

Phase A — KNOWN-RULE PUZZLES (~19 puzzles from expanded_investigation.jsonl):
  We already have a (transform, op_sem, qsem) that fits examples + matches gold.
  For each such puzzle, enumerate ALL bijections satisfying examples under
  that specific rule (no need to search the whole grammar). Then for each such
  bijection, test the same qsem on the query — record those that match gold.

Phase B — UNKNOWN-RULE PUZZLES (~145 puzzles):
  No rule found. Try a narrow grammar (standard arithmetic + concat) and
  enumerate bijections, looking for gold matches under any qsem.

Output: cryptarithm_guess_plan/data/gold_bijections.jsonl
  One JSONL row per puzzle with:
    - id, gold, n_syms, ex_ops, qop
    - first_seen: list of symbols in order of first occurrence
    - symbol_freq: occurrence count per symbol
    - all_hits: list of {rule, mapping, qsem} that produce gold
    - phase: 'A' (known rule) or 'B' (broad search) or 'skip'
"""
from __future__ import annotations
import sys
import json
import time
from pathlib import Path
from itertools import product
from collections import Counter

import pandas as pd
import z3

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cryptag.parse import parse_puzzle  # noqa: E402


OP_FUNCS = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "abs_diff": lambda a, b: abs(a - b),
    "rev_sub": lambda a, b: b - a,
    "mul": lambda a, b: a * b,
    "concat": lambda a, b: int(f"{a}{b}"),
    "reverse_concat": lambda a, b: int(f"{b}{a}"),
    "add+1": lambda a, b: a + b + 1,
    "add-1": lambda a, b: a + b - 1,
    "sub+1": lambda a, b: a - b + 1,
    "sub-1": lambda a, b: a - b - 1,
    "mul+1": lambda a, b: a * b + 1,
    "mul-1": lambda a, b: a * b - 1,
    "min": min,
    "max": max,
}
ALL_QUERY_SEMANTICS = list(OP_FUNCS.keys())

EX_SEMS_NARROW = ["add", "sub", "abs_diff", "rev_sub", "mul", "concat", "reverse_concat"]
TRANSFORMS_NARROW = [
    (False, False, False),
    (True, True, False),
    (False, True, False),
    (False, False, True),
]


def reverse_int(n):
    if n < 0:
        return -int(str(-n)[::-1])
    return int(str(n)[::-1])


def collect_symbols(p):
    s = set()
    for eq in p.examples:
        for chunk in eq.operands_sym:
            s |= set(chunk)
        s |= set(eq.rhs_sym)
    for chunk in p.query.operands_sym:
        s |= set(chunk)
    return s


def symbol_order_first_seen(p):
    seen = []
    seen_set = set()
    for eq in p.examples:
        for chunk in eq.operands_sym + [eq.rhs_sym]:
            for ch in chunk:
                if ch not in seen_set:
                    seen.append(ch)
                    seen_set.add(ch)
    for chunk in p.query.operands_sym:
        for ch in chunk:
            if ch not in seen_set:
                seen.append(ch)
                seen_set.add(ch)
    return seen


def symbol_frequency(p):
    cnt = Counter()
    for eq in p.examples:
        for chunk in eq.operands_sym:
            for ch in chunk:
                cnt[ch] += 1
        for ch in eq.rhs_sym:
            cnt[ch] += 1
    for chunk in p.query.operands_sym:
        for ch in chunk:
            cnt[ch] += 1
    return cnt


def _z3_value(syms_list, zsyms, reverse):
    if reverse:
        syms_list = list(reversed(syms_list))
    total = z3.IntVal(0)
    for sy in syms_list:
        total = total * 10 + zsyms[sy]
    return total


def _z3_op_expr(a_val, b_val, sem, len_a, len_b):
    if sem == "add": return a_val + b_val
    if sem == "sub": return a_val - b_val
    if sem == "abs_diff":
        d = a_val - b_val
        return z3.If(d >= 0, d, -d)
    if sem == "rev_sub": return b_val - a_val
    if sem == "mul": return a_val * b_val
    if sem == "concat":
        return a_val * (10 ** len_b) + b_val
    if sem == "reverse_concat":
        return b_val * (10 ** len_a) + a_val
    if sem == "add+1": return a_val + b_val + 1
    if sem == "add-1": return a_val + b_val - 1
    if sem == "sub+1": return a_val - b_val + 1
    if sem == "sub-1": return a_val - b_val - 1
    if sem == "mul+1": return a_val * b_val + 1
    if sem == "mul-1": return a_val * b_val - 1
    if sem == "min":
        return z3.If(a_val <= b_val, a_val, b_val)
    if sem == "max":
        return z3.If(a_val >= b_val, a_val, b_val)
    return None


def find_bijections_z3(p, syms, rev_ops, rev_res, drop_lz, op_sem_dict,
                       max_models=100, timeout_ms=3000):
    s = z3.Solver()
    s.set("timeout", timeout_ms)
    zsyms = {sy: z3.Int(f"d_{i}") for i, sy in enumerate(syms)}
    for v in zsyms.values():
        s.add(v >= 0, v <= 9)
    s.add(z3.Distinct(*zsyms.values()))
    for eq in p.examples:
        sem = op_sem_dict.get(eq.operator)
        if sem is None:
            return []
        a_val = _z3_value(list(eq.operands_sym[0]), zsyms, rev_ops)
        b_val = _z3_value(list(eq.operands_sym[1]), zsyms, rev_ops)
        r_expr = _z3_op_expr(a_val, b_val, sem,
                              len(eq.operands_sym[0]), len(eq.operands_sym[1]))
        if r_expr is None:
            return []
        if rev_res:
            rhs_target = _z3_value(list(reversed(eq.rhs_sym)), zsyms, False)
        else:
            rhs_target = _z3_value(list(eq.rhs_sym), zsyms, False)
        s.add(r_expr == rhs_target, r_expr >= 0)
        if not drop_lz and len(eq.rhs_sym) > 1:
            s.add(rhs_target >= 10 ** (len(eq.rhs_sym) - 1))
    models = []
    while len(models) < max_models:
        chk = s.check()
        if chk != z3.sat:
            break
        m = s.model()
        mapping = {sy: m[z3.Int(f"d_{i}")].as_long() for i, sy in enumerate(syms)}
        models.append(mapping)
        s.add(z3.Or(*[z3.Int(f"d_{i}") != mapping[sy] for i, sy in enumerate(syms)]))
    return models


def apply_op_and_encode(a_int, b_int, op_sem, rev_ops, rev_res, drop_lz, mapping):
    fn = OP_FUNCS.get(op_sem)
    if fn is None: return None
    if rev_ops:
        a_int = reverse_int(a_int); b_int = reverse_int(b_int)
    try: r = fn(a_int, b_int)
    except: return None
    if r is None or r < 0: return None
    if rev_res: r = reverse_int(r)
    if r < 0: return None
    s = str(r)
    if drop_lz: s = s.lstrip("0") or "0"
    inv = {v: k for k, v in mapping.items()}
    try: return "".join(inv[int(d)] for d in s)
    except KeyError: return None


def enumerate_all_hits_for_rule(p, syms, rev_ops, rev_res, drop_lz, op_sem_dict,
                                 gold, max_models=100, timeout_ms=3000):
    """Given a fixed rule, enumerate ALL bijections satisfying examples, and
    check each against gold under EVERY query semantic.
    Returns list of {mapping, qsem} that produce gold.
    """
    bijs = find_bijections_z3(p, syms, rev_ops, rev_res, drop_lz, op_sem_dict,
                              max_models=max_models, timeout_ms=timeout_ms)
    hits = []
    for mapping in bijs:
        try:
            qa = int("".join(str(mapping[s]) for s in p.query.operands_sym[0]))
            qb = int("".join(str(mapping[s]) for s in p.query.operands_sym[1]))
        except (KeyError, ValueError):
            continue
        for qsem in ALL_QUERY_SEMANTICS:
            pred = apply_op_and_encode(qa, qb, qsem, rev_ops, rev_res, drop_lz, mapping)
            if pred == gold:
                hits.append({"mapping": mapping, "qsem": qsem})
                break
    return hits, len(bijs)


def investigate_puzzle(pid, prompt, gold, known_rule=None, time_budget_s=20.0):
    t0 = time.monotonic()
    try:
        p = parse_puzzle(prompt)
    except Exception as e:
        return {"id": pid, "error": f"parse: {e}", "gold": gold}

    syms = sorted(collect_symbols(p))
    n_syms = len(syms)
    first_seen = symbol_order_first_seen(p)
    freq = symbol_frequency(p)
    base = {
        "id": pid,
        "gold": gold,
        "n_syms": n_syms,
        "first_seen": first_seen,
        "symbol_freq": dict(freq),
    }
    if n_syms > 10:
        return {**base, "skip_reason": "too_many_syms", "phase": "skip"}
    if p.query.operator is None:
        return {**base, "skip_reason": "no_query_op", "phase": "skip"}

    ex_ops = sorted({eq.operator for eq in p.examples})
    qop = p.query.operator
    base["ex_ops"] = ex_ops
    base["qop"] = qop

    a_str = "".join(p.query.operands_sym[0])
    b_str = "".join(p.query.operands_sym[1]) if len(p.query.operands_sym) >= 2 else ""
    if a_str + b_str == gold:
        base["concat_fallback"] = "concat"
    elif b_str + a_str == gold:
        base["concat_fallback"] = "reverse_concat"
    else:
        base["concat_fallback"] = None

    all_hits = []

    if known_rule is not None:
        # Phase A: enumerate bijections under known rule + neighbors
        rev_ops = known_rule["rev_ops"]
        rev_res = known_rule["rev_res"]
        drop_lz = known_rule["drop_lz"]
        op_sem_dict = dict(known_rule["op_sem"])
        op_sem_dict[qop] = "add"  # placeholder
        hits, n_bijs = enumerate_all_hits_for_rule(
            p, syms, rev_ops, rev_res, drop_lz, op_sem_dict, gold,
            max_models=200, timeout_ms=5000,
        )
        for h in hits:
            all_hits.append({
                "rev_ops": rev_ops, "rev_res": rev_res, "drop_lz": drop_lz,
                "op_sem": dict(known_rule["op_sem"]),
                "qsem": h["qsem"],
                "mapping": h["mapping"],
            })
        base["n_bijections_under_rule"] = n_bijs
        base["phase"] = "A"
    else:
        # Phase B: try narrow grammar
        base["phase"] = "B"
        base["n_bijections_under_rule"] = 0
        for tx in TRANSFORMS_NARROW:
            if time.monotonic() - t0 > time_budget_s: break
            rev_ops, rev_res, drop_lz = tx
            for choice in product(*[EX_SEMS_NARROW for _ in ex_ops]):
                if time.monotonic() - t0 > time_budget_s: break
                op_sem_dict = dict(zip(ex_ops, choice))
                op_sem_dict[qop] = "add"
                hits, n_bijs = enumerate_all_hits_for_rule(
                    p, syms, rev_ops, rev_res, drop_lz, op_sem_dict, gold,
                    max_models=30, timeout_ms=800,
                )
                if hits:
                    for h in hits:
                        all_hits.append({
                            "rev_ops": rev_ops, "rev_res": rev_res, "drop_lz": drop_lz,
                            "op_sem": {k: v for k, v in op_sem_dict.items() if k != qop},
                            "qsem": h["qsem"],
                            "mapping": h["mapping"],
                        })
                    base["n_bijections_under_rule"] = max(base["n_bijections_under_rule"], n_bijs)

    base["n_hits"] = len(all_hits)
    base["all_hits"] = all_hits
    base["elapsed_s"] = time.monotonic() - t0
    return base


def main():
    splits = json.load(open("cryptarithm_guess_plan/data/splits/guess_splits.json"))
    all_ids = splits["guess_train"] + splits["guess_val"] + splits["guess_test"]
    df = pd.read_csv("dataset/train.csv").set_index("id")

    # Load Phase-A puzzle rules from expanded_investigation
    expanded = {}
    for line in open("cryptarithm_guess_plan/data/expanded_investigation.jsonl"):
        d = json.loads(line)
        if d.get("first_hit"):
            expanded[d["id"]] = d["first_hit"]

    print(f"Loaded {len(expanded)} known-rule puzzles for Phase A", flush=True)

    time_budget = float(sys.argv[1]) if len(sys.argv) > 1 else 12.0
    output_path = Path("cryptarithm_guess_plan/data/gold_bijections.jsonl")
    t0 = time.monotonic()
    results = []
    n_with_hits = 0
    for i, pid in enumerate(all_ids):
        prompt = df.loc[pid, "prompt"]
        gold = df.loc[pid, "answer"]
        known_rule = expanded.get(pid)
        # known_rule needs to be a dict with rev_ops, rev_res, drop_lz, op_sem
        if known_rule is not None:
            # The format in expanded_investigation differs slightly
            # ex: {'rev_ops': false, 'rev_res': false, ...}
            kr = {
                "rev_ops": known_rule["rev_ops"],
                "rev_res": known_rule["rev_res"],
                "drop_lz": known_rule["drop_lz"],
                "op_sem": known_rule.get("op_sem", {}),
            }
        else:
            kr = None
        r = investigate_puzzle(pid, prompt, gold, known_rule=kr, time_budget_s=time_budget)
        results.append(r)
        if r.get("n_hits", 0) > 0:
            n_with_hits += 1
        cf = r.get("concat_fallback") or "-"
        n_hits = r.get("n_hits", 0)
        elapsed = r.get("elapsed_s", 0)
        skip = r.get("skip_reason", "")
        phase = r.get("phase", "?")
        print(f"[{i+1:3}/{len(all_ids)}] {r['id']} {phase} syms={r.get('n_syms','?')} "
              f"cf={cf:<8} hits={n_hits:>3} ({elapsed:.1f}s) {skip}", flush=True)
        if (i + 1) % 20 == 0:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w") as f:
                for r2 in results:
                    f.write(json.dumps(r2, default=str) + "\n")

    print()
    elapsed_total = time.monotonic() - t0
    print(f"Final: {n_with_hits}/{len(all_ids)} = {100*n_with_hits/len(all_ids):.1f}% with hits")
    print(f"Total time: {elapsed_total:.0f}s")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for r in results:
            f.write(json.dumps(r, default=str) + "\n")
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
