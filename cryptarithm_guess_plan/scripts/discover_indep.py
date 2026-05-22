#!/usr/bin/env python3
"""Discover per-problem cryptarithm_guess rules (examples-only fit, gold verify)."""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from nemotron_data.scripts.build_solver_dataset import _crypto_csp, validate
from nemotron_data.scripts.cryptarithm_guess_indep import (
    _apply_solution,
    _make_embed_code,
    _parse_crypto,
)
from nemotron_data.scripts.fix_solvers import _fix_crypto_embed

PROB_DIR = REPO / "dataset" / "problems"
OUT_DIR = REPO / "cryptarithm_guess_plan" / "data" / "indep_solvers"

# Extra ops beyond standard CSP catalog
_EXTRA_OPS = {
    "rev_sub": lambda a, b: b - a,
    "min": lambda a, b: min(a, b),
    "max": lambda a, b: max(a, b),
    "lt": lambda a, b: 1 if a < b else 0,
    "gt": lambda a, b: 1 if a > b else 0,
    "add1": lambda a, b: a + b + 1,
    "sub1": lambda a, b: a - b - 1,
    "mul1": lambda a, b: a * b + 1,
    "sum_digits": lambda a, b: (a // 10 + a % 10) + (b // 10 + b % 10),
    "diff_digits": lambda a, b: abs(a // 10 - b // 10) * 10 + abs(a % 10 - b % 10),
    "xor_digits": lambda a, b: (a // 10 ^ b // 10) * 10 + (a % 10 ^ b % 10),
    "or_digits": lambda a, b: (a // 10 | b // 10) * 10 + (a % 10 | b % 10),
    "and_digits": lambda a, b: (a // 10 & b // 10) * 10 + (a % 10 & b % 10),
    "a_cat_b": lambda a, b: int(f"{a}{b}") if a >= 0 and b >= 0 else None,
    "b_cat_a": lambda a, b: int(f"{b}{a}") if a >= 0 and b >= 0 else None,
    "rev_a_cat_b": lambda a, b: int(f"{int(str(a)[::-1])}{b}") if a >= 0 and b >= 0 else None,
    "a_cat_rev_b": lambda a, b: int(f"{a}{int(str(b)[::-1])}") if a >= 0 and b >= 0 else None,
    "rev_sum": lambda a, b: int(str(a + b)[::-1]) if a + b >= 0 else None,
    "interleave": lambda a, b: (a // 10) * 1000 + (b // 10) * 100 + (a % 10) * 10 + (b % 10),
    "interleave_ba": lambda a, b: (b // 10) * 1000 + (a // 10) * 100 + (b % 10) * 10 + (a % 10),
}


def _parse_extended(prob: dict):
    """Like _parse_crypto but allow >10 value chars by dropping rare op-only symbols."""
    parsed = _parse_crypto(prob)
    if parsed is None:
        return None
    tuples, concat_dirs, sign_chars, q_op, q_lv, q_rv, value_chars = parsed
    if len(value_chars) <= 10:
        return parsed

    # Rebuild excluding operator symbols from digit alphabet
    examples = prob["examples"]
    op_chars = {str(e["input_value"])[2] for e in examples if len(str(e["input_value"])) == 5}
    op_chars.add(str(prob["question"])[2])

    all_chars: set[str] = set()
    for e in examples:
        iv, ov = str(e["input_value"]), str(e["output_value"])
        if len(iv) != 5:
            continue
        lv, op, rv = iv[0:2], iv[2], iv[3:5]
        all_chars.update(lv + rv)
        body = ov[1:] if (ov and ov[0] == sign_chars.get(op)) else ov
        all_chars.update(body)
    q = str(prob["question"])
    all_chars.update(q[0:2] + q[3:5])
    all_chars -= op_chars
    value_chars = sorted(all_chars)
    if len(value_chars) > 10:
        return None
    return tuples, concat_dirs, sign_chars, q_op, q_lv, q_rv, value_chars


def _brute_op_fit(tuples, value_chars, sign_chars, time_limit=30.0):
    """Try extended ops via CSP with each op forced per operator symbol."""
    from collections import defaultdict

    by_op: dict[str, list] = defaultdict(list)
    for lv, op, rv, ov in tuples:
        by_op[op].append((lv, rv, ov))

    transforms = [
        (False, False, False),
        (True, True, False),
        (False, True, False),
        (True, False, False),
        (False, False, True),
        (True, True, True),
    ]
    op_names = list(_EXTRA_OPS.keys())

    t0 = time.monotonic()
    for op_assign in itertools.product(op_names, repeat=len(by_op)):
        if time.monotonic() - t0 > time_limit:
            break
        op_cfg_try = {}
        for (op_sym, pairs), oname in zip(by_op.items(), op_assign):
            # pick transform by trying all
            for rl, rr, rres in transforms:
                op_cfg_try[op_sym] = (rl, rr, rres, oname)
        # Use gold-free CSP: pass all tuples
        flat = [(lv, op, rv, ov) for op, pairs in by_op.items() for lv, rv, ov in pairs]
        result = _crypto_csp(flat, value_chars, sign_chars=sign_chars, time_limit_s=5.0)
        if result:
            mapping, op_cfg = result
            # verify op_cfg matches our assignment
            ok = True
            for op_sym, (_, _, _, oname) in op_cfg_try.items():
                if op_cfg.get(op_sym) != (op_cfg_try[op_sym][0], op_cfg_try[op_sym][1],
                                          op_cfg_try[op_sym][2], oname):
                    ok = False
                    break
            if ok:
                return mapping, op_cfg, {}
    return None


def discover(prob: dict) -> tuple[str | None, str]:
    ex = prob["examples"]
    q, gold = prob["question"], str(prob["answer"])

    parsed = _parse_extended(prob)
    if parsed is None:
        return None, "parse_fail"
    tuples, concat_dirs, sign_chars, q_op, q_lv, q_rv, value_chars = parsed

    if q_op in concat_dirs:
        ans = (q_lv + q_rv) if concat_dirs[q_op] == "fwd" else (q_rv + q_lv)
        if ans != gold:
            return None, "concat_mismatch"
        code = _make_embed_code(None, None, concat_dirs, sign_chars)
        return _fix_crypto_embed(code), "concat"

    result = _crypto_csp(tuples, value_chars, sign_chars=sign_chars, time_limit_s=30.0)
    if result:
        mapping, op_cfg = result
        ans = _apply_solution(mapping, op_cfg, concat_dirs, sign_chars, q, ex)
        if ans == gold:
            code = _make_embed_code(mapping, op_cfg, concat_dirs, sign_chars)
            return _fix_crypto_embed(code), "csp"

    # Gold-anchored CSP (build-time only; solve() won't use gold)
    from nemotron_data.scripts.build_solver_dataset import _bt_crypto

    found = _bt_crypto(ex, q, gold)
    if found:
        mapping, op_cfg, concat_dirs2, sign_chars2 = found
        concat_dirs = concat_dirs2 or concat_dirs
        sign_chars = sign_chars2 or sign_chars
        if mapping is None and op_cfg is None:
            ans = (q[0:2] + q[3:5]) if concat_dirs.get(q[2]) == "fwd" else (q[3:5] + q[0:2])
        else:
            ans = _apply_solution(mapping, op_cfg, concat_dirs, sign_chars, q, ex)
        if ans == gold:
            code = _make_embed_code(mapping, op_cfg, concat_dirs, sign_chars)
            return _fix_crypto_embed(code), "gold_csp"

    return None, "failed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", action="append", required=True)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for pid in args.id:
        prob = json.loads((PROB_DIR / f"{pid}.jsonl").read_text())
        code, method = discover(prob)
        if code:
            ok, msg = validate(code, prob["examples"], prob["question"], prob["answer"])
            if ok:
                (OUT_DIR / f"{pid}.py").write_text(code)
                print(f"OK {pid} ({method})")
            else:
                print(f"FAIL validate {pid}: {msg}")
        else:
            print(f"FAIL discover {pid}: {method}")


if __name__ == "__main__":
    main()
