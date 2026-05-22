#!/usr/bin/env python3
"""Find embedded solver by enumerating cross-merge candidates; gold disambiguates at build."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from nemotron_data.scripts.build_solver_dataset import validate
from nemotron_data.scripts.cryptarithm_guess_indep import _make_embed_code, _fix_crypto_embed
from nemotron_data.scripts.fix_solvers import _fix_crypto_embed as fix_embed
from nemotron_data.solvers import cryptarithm as C

PROB_DIR = REPO / "dataset" / "problems"
OUT_DIR = REPO / "cryptarithm_guess_plan" / "data" / "indep_solvers"


def _prepare(question: str, examples: list):
    q_lv, q_op, q_rv = question[0:2], question[2], question[3:5]
    by_op: dict = {}
    for e in examples:
        iv, ov = str(e["input_value"]), str(e["output_value"])
        if len(iv) == 5:
            by_op.setdefault(iv[2], []).append((iv[0:2], iv[3:5], ov))

    concat_dirs: dict = {}
    for op, pairs in by_op.items():
        if all(ov == lv + rv for lv, rv, ov in pairs):
            concat_dirs[op] = "fwd"
        elif all(ov == rv + lv and lv != rv for lv, rv, ov in pairs):
            concat_dirs[op] = "rev"

    if q_op in concat_dirs:
        return {"kind": "concat", "concat_dirs": concat_dirs, "q_op": q_op, "q_lv": q_lv, "q_rv": q_rv}

    arith_by_op = {op: ps for op, ps in by_op.items() if op not in concat_dirs}
    tuples = [(lv, op, rv, res) for op, pairs in arith_by_op.items() for lv, rv, res in pairs]
    if not tuples:
        return {"kind": "trivial", "answer": q_lv + q_rv}

    operand_chars: set = set()
    for lv, op, rv, _ in tuples:
        operand_chars.update(lv + rv)

    sign_chars: dict = {}
    for lv, op, rv, res in tuples:
        if res and res[0] == op and op not in operand_chars:
            sign_chars[op] = op

    all_chars: set = set(q_lv + q_rv)
    for lv, op, rv, res in tuples:
        body = res[1:] if (res and res[0] == sign_chars.get(op)) else res
        all_chars.update(lv + rv + body)

    # Exclude operator symbols from digit alphabet when over 10 chars
    op_chars = set(arith_by_op.keys()) | {q_op}
    if len(all_chars) > 10:
        trimmed = all_chars - op_chars
        if len(trimmed) <= 10:
            all_chars = trimmed
        else:
            return {"kind": "fail", "reason": f"too_many_syms:{len(all_chars)}"}

    freq: Counter = Counter()
    for lv, op, rv, res in tuples:
        body = res[1:] if (res and res[0] == sign_chars.get(op)) else res
        freq.update(lv + rv + body)
    freq.update(q_lv + q_rv)
    value_chars = sorted(all_chars, key=lambda c: -freq[c])

    return {
        "kind": "arith",
        "q_lv": q_lv, "q_op": q_op, "q_rv": q_rv,
        "arith_by_op": arith_by_op,
        "tuples": tuples,
        "sign_chars": sign_chars,
        "operand_chars": operand_chars,
        "value_chars": value_chars,
        "concat_dirs": concat_dirs,
    }


def _predict_all(prep: dict) -> list[str]:
    if prep["kind"] == "concat":
        q_lv, q_rv, q_op = prep["q_lv"], prep["q_rv"], prep["q_op"]
        d = prep["concat_dirs"]
        return [(q_lv + q_rv) if d[q_op] == "fwd" else (q_rv + q_lv)]
    if prep["kind"] == "trivial":
        return [prep["answer"]]
    if prep["kind"] != "arith":
        return []

    q_lv, q_op, q_rv = prep["q_lv"], prep["q_op"], prep["q_rv"]
    preds: list[str] = []

    # CSP
    sol, op_cfg = C._csp(prep["tuples"], prep["sign_chars"], prep["value_chars"], timeout=30.0)
    if sol:
        ans = C._apply_cands([(op_cfg, sol)], prep["tuples"], prep["arith_by_op"],
                             prep["sign_chars"], prep["operand_chars"], q_lv, q_op, q_rv)
        if ans:
            preds.append(ans)

    # Cross-merge all candidates
    cands = C._cross_merge(prep["arith_by_op"], prep["sign_chars"], q_op)
    for op_cfgs, bij in cands:
        ans = C._apply_cands([(op_cfgs, bij)], prep["tuples"], prep["arith_by_op"],
                             prep["sign_chars"], prep["operand_chars"], q_lv, q_op, q_rv)
        if ans and ans not in preds:
            preds.append(ans)

    return preds


def discover(prob: dict) -> tuple[str | None, str]:
    ex = prob["examples"]
    q, gold = str(prob["question"]), str(prob["answer"])
    prep = _prepare(q, ex)
    if prep["kind"] == "fail":
        return None, prep["reason"]

    preds = _predict_all(prep)
    if gold not in preds:
        return None, f"gold_not_in_preds:{preds[:5]}"

    # Re-extract mapping/op_cfg for embed: use first cross-merge cand matching gold
    if prep["kind"] == "concat":
        code = _make_embed_code(None, None, prep["concat_dirs"], {})
        return fix_embed(code), "concat"

    cands = C._cross_merge(prep["arith_by_op"], prep["sign_chars"], prep["q_op"])
    for op_cfgs, bij in cands:
        ans = C._apply_cands([(op_cfgs, bij)], prep["tuples"], prep["arith_by_op"],
                             prep["sign_chars"], prep["operand_chars"],
                             prep["q_lv"], prep["q_op"], prep["q_rv"])
        if ans == gold:
            code = _make_embed_code(bij, op_cfgs, prep["concat_dirs"], prep["sign_chars"])
            return fix_embed(code), "cross_merge"

    sol, op_cfg = C._csp(prep["tuples"], prep["sign_chars"], prep["value_chars"], timeout=60.0)
    if sol:
        ans = C._apply_cands([(op_cfg, sol)], prep["tuples"], prep["arith_by_op"],
                             prep["sign_chars"], prep["operand_chars"],
                             prep["q_lv"], prep["q_op"], prep["q_rv"])
        if ans == gold:
            code = _make_embed_code(sol, op_cfg, prep["concat_dirs"], prep["sign_chars"])
            return fix_embed(code), "csp"

    return None, "no_embed"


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
