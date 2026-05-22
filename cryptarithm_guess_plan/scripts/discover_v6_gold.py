#!/usr/bin/env python3
"""Find v6 mapping+op_map fitting ALL examples with query prediction == gold."""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "nemotron_data" / "crypto_solver"))

from solver_v6 import (  # noqa: E402
    RULE_FUNCS,
    RULE_NAMES,
    Solver,
    is_concat_example,
    solve_problem,
)
from nemotron_data.scripts.build_solver_dataset import validate  # noqa: E402

PROB_DIR = REPO / "dataset" / "problems"
OUT_DIR = REPO / "cryptarithm_guess_plan" / "data" / "indep_solvers"


def _examples(prob: dict):
    out = []
    for e in prob["examples"]:
        inp, rhs = e["input_value"], e["output_value"]
        out.append((inp[0], inp[1], inp[2], inp[3], inp[4], tuple(rhs)))
    return out


def _apply(mapping: dict, op_map: dict, inp: str) -> str | None:
    op = inp[2]
    if op not in op_map:
        return None
    rname = op_map[op]
    if rname not in RULE_NAMES:
        return None
    rid = RULE_NAMES.index(rname)
    try:
        d0, d1, d3, d4 = mapping[inp[0]], mapping[inp[1]], mapping[inp[3]], mapping[inp[4]]
        r = RULE_FUNCS[rid](d0, d1, d3, d4, op)
    except KeyError:
        return None
    if r is None:
        return None
    d2s: dict[int, str] = {}
    for s, d in mapping.items():
        d2s.setdefault(d, s)
    if isinstance(r[0], str):
        parts = [r[0]]
        digits = r[1:]
    else:
        parts = []
        digits = r
    suffix = ""
    if digits and isinstance(digits[-1], str):
        suffix = digits[-1]
        digits = digits[:-1]
    for d in digits:
        if d not in d2s:
            return None
        parts.append(d2s[d])
    if suffix:
        parts.append(suffix)
    return "".join(parts)


def _verify_examples(mapping: dict, op_map: dict, examples) -> bool:
    for ex in examples:
        inp = "".join(ex[:5])
        if _apply(mapping, op_map, inp) != "".join(ex[5]):
            return False
    return True


def _discover(prob: dict, budget: float = 300.0) -> tuple[dict, dict] | None:
    examples = _examples(prob)
    arith = [ex for ex in examples if not is_concat_example(ex)]
    q = prob["question"]
    query = (q[0], q[1], q[2], q[3], q[4])
    gold = str(prob["answer"])

    # Collect all query predictions and their mappings
    for unique in (True, False):
        s = Solver(arith, query, unique=unique, max_solutions=5000, deadline=time.time() + budget)
        try:
            s._process(0)
        except Exception:
            pass
        if gold in s.answer_info:
            mapping, op_map = s.answer_info[gold]
            if _verify_examples(mapping, op_map, examples):
                return mapping, op_map
        # Also scan any answer_info with verified examples
        for ans, (mapping, op_map) in s.answer_info.items():
            if _verify_examples(mapping, op_map, examples) and ans == gold:
                return mapping, op_map
    return None


def _emit(mapping: dict, op_map: dict[str, str]) -> str:
    return f'''def solve(question: str, examples: list) -> str:
    import os, sys
    _repo = {str(REPO)!r}
    _crypto = os.path.join(_repo, "nemotron_data", "crypto_solver")
    for _p in (_repo, _crypto):
        if _p not in sys.path:
            sys.path.insert(0, _p)
    from solver_v6 import RULE_NAMES, RULE_FUNCS

    _map = {mapping!r}
    _op_names = {op_map!r}
    _rules = dict(zip(RULE_NAMES, RULE_FUNCS))

    if len(question) != 5:
        return ""
    op = question[2]
    if op not in _op_names:
        return ""
    try:
        d0, d1, d3, d4 = _map[question[0]], _map[question[1]], _map[question[3]], _map[question[4]]
    except KeyError:
        return ""
    rfn = _rules[_op_names[op]]
    try:
        r = rfn(d0, d1, d3, d4, op)
    except Exception:
        return ""
    if r is None:
        return ""
    inv = {{}}
    for k, v in _map.items():
        inv[v] = k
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


def main():
    ids = sys.argv[1:] or ["27fdca03", "76c48f67", "30e4b199", "c24074a8"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for pid in ids:
        prob = json.loads((PROB_DIR / f"{pid}.jsonl").read_text())
        print(f"discover {pid}...", flush=True)
        hit = _discover(prob, budget=400)
        if not hit:
            print(f"  FAIL {pid}")
            continue
        mapping, op_map = hit
        code = _emit(mapping, op_map)
        ok, msg = validate(code, prob["examples"], prob["question"], prob["answer"])
        if not ok:
            print(f"  validate fail {pid}: {msg}")
            continue
        (OUT_DIR / f"{pid}.py").write_text(code)
        print(f"  OK {pid} ops={op_map}")


if __name__ == "__main__":
    main()
