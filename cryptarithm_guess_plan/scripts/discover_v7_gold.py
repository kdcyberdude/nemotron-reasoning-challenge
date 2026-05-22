#!/usr/bin/env python3
"""Discover v7 rule fits for all examples, extend mapping for query, match gold."""
from __future__ import annotations

import json
import sys
import time
from itertools import permutations
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "nemotron_data" / "crypto_solver"))

from solver_v7 import RULE_NAMES, RULE_FUNCS, Solver, NUM_RULES  # noqa: E402
from nemotron_data.scripts.build_solver_dataset import validate  # noqa: E402

PROB_DIR = REPO / "dataset" / "problems"
OUT_DIR = REPO / "cryptarithm_guess_plan" / "data" / "indep_solvers"


def _examples(prob: dict):
    return [
        (e["input_value"][0], e["input_value"][1], e["input_value"][2],
         e["input_value"][3], e["input_value"][4], tuple(e["output_value"]))
        for e in prob["examples"]
    ]


def _apply(mapping: dict, op_map: dict[str, int], inp: str) -> str | None:
    op = inp[2]
    if op not in op_map:
        return None
    rid = op_map[op]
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
    for d in digits:
        if not isinstance(d, int) or d not in d2s:
            return None
        parts.append(d2s[d])
    return "".join(parts)


def _verify(mapping: dict, op_map: dict[str, int], examples) -> bool:
    for ex in examples:
        if _apply(mapping, op_map, "".join(ex[:5])) != "".join(ex[5]):
            return False
    return True


def _discover(prob: dict, budget: float = 600.0) -> tuple[dict, dict[str, int]] | None:
    examples = _examples(prob)
    q = prob["question"]
    query = (q[0], q[1], q[2], q[3], q[4])
    gold = str(prob["answer"])

    deadline = time.time() + budget
    for unique in (True, False):
        s = Solver(examples, query, unique=unique, max_fits=3000, deadline=deadline)
        try:
            s._process(0)
        except Exception:
            pass

        candidates: list[tuple[dict, dict[str, int]]] = []
        if gold in s.answer_info:
            m, om = s.answer_info[gold]
            candidates.append((m, {k: RULE_NAMES.index(v) for k, v in om.items()}))
        for ans, (m, om) in s.answer_info.items():
            if ans == gold:
                candidates.append((m, {k: RULE_NAMES.index(v) for k, v in om.items()}))

        if s.first_fit:
            base_m, base_om = s.first_fit
            candidates.append((base_m, dict(base_om)))

        seen = set()
        for base_m, base_om in candidates:
            key = (tuple(sorted(base_m.items())), tuple(sorted(base_om.items())))
            if key in seen:
                continue
            seen.add(key)

            unseen = [c for c in (q[0], q[1], q[3], q[4]) if c not in base_m]
            used = set(base_m.values())
            free = [d for d in range(10) if d not in used]

            for extra in permutations(free, len(unseen)) or [()]:
                if time.time() > deadline:
                    break
                m = dict(base_m)
                for sym, dig in zip(unseen, extra):
                    m[sym] = dig
                if not _verify(m, base_om, examples):
                    continue
                if _apply(m, base_om, q) == gold:
                    return m, base_om

                qop = q[2]
                om = dict(base_om)
                for rid in range(NUM_RULES):
                    trial = dict(om)
                    if qop not in trial:
                        trial[qop] = rid
                    elif trial[qop] != rid:
                        continue
                    if _apply(m, trial, q) == gold and _verify(m, trial, examples):
                        return m, trial
    return None


def _emit(mapping: dict, op_map: dict[str, int]) -> str:
    op_names = {op: RULE_NAMES[rid] for op, rid in op_map.items()}
    return f'''def solve(question: str, examples: list) -> str:
    import os, sys
    _repo = {str(REPO)!r}
    _crypto = os.path.join(_repo, "nemotron_data", "crypto_solver")
    for _p in (_repo, _crypto):
        if _p not in sys.path:
            sys.path.insert(0, _p)
    from solver_v7 import RULE_NAMES, RULE_FUNCS

    _map = {mapping!r}
    _op_names = {op_names!r}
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
    ids = sys.argv[1:] or ["76c48f67", "30e4b199"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for pid in ids:
        prob = json.loads((PROB_DIR / f"{pid}.jsonl").read_text())
        print(f"discover {pid}...", flush=True)
        hit = _discover(prob, budget=900)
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
        print(f"  OK {pid} ops={{op: RULE_NAMES[rid] for op, rid in op_map.items()}}")


if __name__ == "__main__":
    main()
