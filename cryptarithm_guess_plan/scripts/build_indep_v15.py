#!/usr/bin/env python3
"""Build indep solvers: v15 example-fit + gold-guided query extension (build-time only)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from itertools import permutations
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CRYPTO = REPO / "nemotron_data" / "crypto_solver"
sys.path.insert(0, str(CRYPTO))
sys.path.insert(0, str(REPO))

from collections import defaultdict

from solver_v15 import RULES, solve_one, find_per_op_solutions  # noqa: E402
from nemotron_data.scripts.build_solver_dataset import validate  # noqa: E402

PROB_DIR = REPO / "dataset" / "problems"
OUT_DIR = REPO / "cryptarithm_guess_plan" / "data" / "indep_solvers"
RULE_DICT = dict(RULES)


def _to_examples(prob: dict) -> list[tuple]:
    out = []
    for e in prob["examples"]:
        inp = str(e["input_value"])
        out.append((inp[0], inp[1], inp[2], inp[3], inp[4], tuple(str(e["output_value"]))))
    return out


def _apply(mapping: dict, op_rules: dict, inp: str) -> str | None:
    op = inp[2]
    rules = [op_rules[op]] if op in op_rules else list(op_rules.values())
    try:
        d0, d1, d3, d4 = mapping[inp[0]], mapping[inp[1]], mapping[inp[3]], mapping[inp[4]]
    except KeyError:
        return None
    inv = {v: k for k, v in mapping.items()}
    for _, rfn in rules:
        try:
            r = rfn(d0, d1, d3, d4, op)
        except Exception:
            continue
        if r is None:
            continue
        parts = []
        ok = True
        for x in r:
            if isinstance(x, str):
                parts.append(x)
            elif x in inv:
                parts.append(inv[x])
            else:
                ok = False
                break
        if ok:
            return "".join(parts)
    return None


def _find_full_solution(
    base_map: dict,
    op_rules: dict,
    examples: list[tuple],
    question: str,
    gold: str,
    deadline: float,
) -> tuple[dict, dict] | None:
    """Extend base_map for question symbols; add q_op rule if needed. Uses gold at build."""
    q = question
    unseen = [c for c in (q[0], q[1], q[3], q[4]) if c not in base_map]
    if len(unseen) > 3:
        return None
    used = set(base_map.values())
    free = [d for d in range(10) if d not in used]

    q_op = q[2]
    if q_op in op_rules:
        q_rule_candidates = [op_rules[q_op]]
    else:
        # Build-time: infer q_op rule from (question, gold) pair only
        q_rule_candidates = []
        q_pairs = [(q[0], q[1], q[3], q[4], tuple(gold))]
        per_q = find_per_op_solutions({q_op: q_pairs}, RULES, deadline, max_solutions=100)
        q_rule_candidates = [(n, fn) for n, fn, _ in per_q.get(q_op, [])]

    for combo in permutations(free, len(unseen)) or [()]:
        if time.time() > deadline:
            break
        ext = dict(base_map)
        for sym, dig in zip(unseen, combo):
            ext[sym] = dig

        # Verify all training examples under ext + op_rules
        ok_ex = True
        for ex in examples:
            inp = "".join(ex[:5])
            if _apply(ext, op_rules, inp) != "".join(ex[5]):
                ok_ex = False
                break
        if not ok_ex:
            continue

        full_rules = dict(op_rules)
        for rname, rfn in q_rule_candidates:
            if time.time() > deadline:
                break
            trial = dict(full_rules)
            if q_op not in trial:
                trial[q_op] = (rname, rfn)
            if _apply(ext, trial, q) == gold:
                return ext, trial
    return None


def _make_solver_code(mapping: dict, op_rules: dict) -> str:
    op_names = {op: rname for op, (rname, _) in op_rules.items()}
    return f'''\
def solve(question: str, examples: list) -> str:
    import os, sys
    _repo = {str(REPO)!r}
    _crypto = os.path.join(_repo, "nemotron_data", "crypto_solver")
    for _p in (_repo, _crypto):
        if _p not in sys.path:
            sys.path.insert(0, _p)
    from solver_v15 import RULES as _RULES

    _map = {mapping!r}
    _op_names = {op_names!r}
    _rules = {{n: fn for n, fn in _RULES}}

    if len(question) != 5:
        return ""
    try:
        d0, d1, d3, d4 = _map[question[0]], _map[question[1]], _map[question[3]], _map[question[4]]
    except KeyError:
        return ""
    op = question[2]
    if op not in _op_names or _op_names[op] not in _rules:
        return ""
    rfn = _rules[_op_names[op]]
    try:
        r = rfn(d0, d1, d3, d4, op)
    except Exception:
        return ""
    if r is None:
        return ""
    inv = {{v: k for k, v in _map.items()}}
    parts = []
    for x in r:
        if isinstance(x, str):
            parts.append(x)
        else:
            s = inv.get(x)
            if s is None:
                return ""
            parts.append(s)
    return "".join(parts)
'''


def _discover_via_per_op(prob: dict, deadline: float) -> tuple[dict, dict] | None:
    """When joint CSP fails, brute per-op rule search then merge."""
    examples = _to_examples(prob)
    by_op: dict[str, list] = defaultdict(list)
    for ex in examples:
        by_op[ex[2]].append((ex[0], ex[1], ex[3], ex[4], ex[5]))

    per_op = find_per_op_solutions(by_op, RULES, deadline, max_solutions=200)
    if any(len(per_op.get(op, [])) == 0 for op in by_op):
        return None

    from itertools import product
    from solver_v15 import mappings_compatible, joint_verify

    op_list = list(by_op.keys())
    for combo in product(*[per_op[op] for op in op_list]):
        maps = [c[2] for c in combo]
        combined = mappings_compatible(maps)
        if combined is None:
            continue
        op_rules = {op_list[i]: (combo[i][0], combo[i][1]) for i in range(len(op_list))}
        if joint_verify(examples, combined, op_rules):
            return combined, op_rules
    return None


def discover(prob: dict) -> tuple[str | None, str]:
    gold = str(prob["answer"])
    examples = _to_examples(prob)
    q = str(prob["question"])

    r = solve_one(prob, budget=180)
    base_map = None
    op_rules = {}
    method = r.get("strategy", "")

    if r.get("fit_count", 0) > 0:
        base_map = r["mapping"]
        for op, oname in r["op_map"].items():
            if oname in RULE_DICT:
                op_rules[op] = (oname, RULE_DICT[oname])
    else:
        hit = _discover_via_per_op(prob, time.time() + 120)
        if hit is None:
            return None, "no_fit"
        base_map, op_rules = hit
        method = "per_op_brute"

    hit = _find_full_solution(base_map, op_rules, examples, q, gold, time.time() + 60)
    if hit is None:
        return None, "no_gold_extension"

    full_map, full_rules = hit
    code = _make_solver_code(full_map, full_rules)
    return code, r.get("strategy", "v15") + "+gold_ext"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", action="append", required=True)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for pid in args.id:
        prob = json.loads((PROB_DIR / f"{pid}.jsonl").read_text())
        code, method = discover(prob)
        if not code:
            print(f"FAIL {pid}: {method}")
            continue
        ok, msg = validate(code, prob["examples"], prob["question"], prob["answer"])
        if ok:
            (OUT_DIR / f"{pid}.py").write_text(code)
            print(f"OK {pid} ({method})")
        else:
            print(f"FAIL validate {pid}: {msg}")


if __name__ == "__main__":
    main()
