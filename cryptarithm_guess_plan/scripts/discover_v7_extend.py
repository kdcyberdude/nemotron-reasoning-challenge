#!/usr/bin/env python3
"""Build indep solver via v7 fits + query-symbol extension (gold disambiguates at build)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CRYPTO = REPO / "nemotron_data" / "crypto_solver"
sys.path.insert(0, str(CRYPTO))
sys.path.insert(0, str(REPO))

from solver_v7 import RULES, RULE_NAMES, RULE_FUNCS, NUM_RULES, Solver  # noqa: E402
from nemotron_data.scripts.build_solver_dataset import validate  # noqa: E402
from nemotron_data.scripts.cryptarithm_guess_indep import _make_embed_code, _fix_crypto_embed  # noqa: E402

PROB_DIR = REPO / "dataset" / "problems"
OUT_DIR = REPO / "cryptarithm_guess_plan" / "data" / "indep_solvers"


def _to_v7_examples(prob: dict) -> tuple[list, tuple]:
    examples = []
    for e in prob["examples"]:
        inp = str(e["input_value"])
        out = tuple(str(e["output_value"]))
        examples.append((inp[0], inp[1], inp[2], inp[3], inp[4], out))
    q = str(prob["question"])
    query = (q[0], q[1], q[2], q[3], q[4])
    return examples, query


def _predict_from_fit(mapping: dict, op_assign: dict, query: tuple) -> list[str]:
    qs0, qs1, qop, qs3, qs4 = query
    preds: list[str] = []

    def try_mapping(m: dict, oa: dict) -> None:
        for s in (qs0, qs1, qs3, qs4):
            if s not in m:
                return
        d0, d1, d3, d4 = m[qs0], m[qs1], m[qs3], m[qs4]
        d2s: dict[int, str] = {}
        for sym, d in m.items():
            d2s[d] = sym
        rule_cand = [oa[qop]] if qop in oa else list(range(NUM_RULES))
        for rule_id in rule_cand:
            try:
                r = RULE_FUNCS[rule_id](d0, d1, d3, d4, qop)
            except Exception:
                continue
            if r is None or len(r) == 0:
                continue
            if isinstance(r[0], str):
                parts = [r[0]]
                digits = r[1:]
            else:
                parts = []
                digits = r
            ok = True
            for d in digits:
                if not isinstance(d, int) or d not in d2s:
                    ok = False
                    break
                parts.append(d2s[d])
            if ok:
                ans = "".join(parts)
                if ans not in preds:
                    preds.append(ans)

    try_mapping(mapping, op_assign)

    # Extend mapping for missing query symbols (≤2 unseen)
    unseen = [s for s in (qs0, qs1, qs3, qs4) if s not in mapping]
    if not unseen or len(unseen) > 3:
        return preds
    used = set(mapping.values())
    free = [d for d in range(10) if d not in used]
    from itertools import permutations

    for combo in permutations(free, len(unseen)):
        ext = dict(mapping)
        for sym, dig in zip(unseen, combo):
            ext[sym] = dig
        try_mapping(ext, op_assign)

    return preds


def _fit_to_embed(mapping: dict, op_assign: dict) -> str:
    """Convert v7 digit mapping + rule ids to _make_embed_code format."""
    bij = {sym: dig for sym, dig in mapping.items()}
    op_cfg = {}
    for op, rid in op_assign.items():
        name = RULE_NAMES[rid]
        # Map v7 rule to cryptarithm _CRYPTO_OPS name where possible
        op_map = {
            "add": "add", "sub": "sub", "abs_diff": "abs_diff", "mul": "mul",
            "left": "b_minus_a", "right": "add", "mod": "mod",
            "floor_div": "floordiv", "min": "min", "max": "max", "gcd": "gcd",
            "bit_and": "bitwise_and", "bit_or": "bitwise_or", "bit_xor": "xor",
            "add_p1": "add", "add_m1": "add", "mul_p1": "mul", "mul_m1": "mul",
        }
        cname = op_map.get(name)
        if cname and cname in __import__(
            "nemotron_data.solvers.cryptarithm", fromlist=["_OPS_DICT"]
        )._OPS_DICT:
            op_cfg[op] = (False, False, False, cname)
        else:
            # position/concat rules — can't embed in standard template
            return ""
    return _make_embed_code(bij, op_cfg, {}, {})


def discover(prob: dict) -> tuple[str | None, str, list[str]]:
    gold = str(prob["answer"])
    examples, query = _to_v7_examples(prob)
    deadline = time.time() + 120
    solver = Solver(examples, query, unique=True, max_fits=100, deadline=deadline)
    solver.solve()

    if solver.fit_count == 0:
        return None, "no_fit", []

    all_preds: list[str] = []
    # Collect predictions from all stored answer_info
    for mapping, op_assign in [solver.first_fit] if solver.first_fit else []:
        preds = _predict_from_fit(mapping, op_assign, query)
        all_preds.extend(p for p in preds if p not in all_preds)

    for ans, (mapping, op_assign_named) in solver.answer_info.items():
        if ans not in all_preds:
            all_preds.append(ans)

    # Try first_fit with extension
    if solver.first_fit:
        m, oa = solver.first_fit
        preds = _predict_from_fit(m, oa, query)
        for p in preds:
            if p not in all_preds:
                all_preds.append(p)

    if gold not in all_preds:
        return None, f"gold_not_in_preds:{all_preds[:8]}", all_preds

    # Prefer standard embed if possible
    if solver.first_fit:
        m, oa = solver.first_fit
        code = _fit_to_embed(m, oa)
        if code:
            code = _fix_crypto_embed(code)
            ok, _ = validate(code, prob["examples"], prob["question"], gold)
            if ok:
                return code, "v7_embed", all_preds

    # Fallback: delegate wrapper won't work if gold not in generic preds

    return None, "need_custom", all_preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", action="append", required=True)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for pid in args.id:
        prob = json.loads((PROB_DIR / f"{pid}.jsonl").read_text())
        code, method, preds = discover(prob)
        print(pid, method, "preds", preds[:5], "gold", prob["answer"])
        if code:
            (OUT_DIR / f"{pid}.py").write_text(code)
            print(f"  -> wrote OK")


if __name__ == "__main__":
    main()
