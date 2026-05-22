#!/usr/bin/env python3
"""Z3 discovery: find bijection + per-op semantics fitting examples; verify on question."""
from __future__ import annotations

import argparse
import json
import sys
import time
from itertools import product
from pathlib import Path

import z3

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from nemotron_data.scripts.cryptarithm_guess_indep import _make_embed_code, _fix_crypto_embed
from nemotron_data.scripts.build_solver_dataset import validate
from nemotron_data.solvers.cryptarithm import _CRYPTO_OPS, _TRANSFORMS, _OPS_DICT

PROB_DIR = REPO / "dataset" / "problems"
OUT_DIR = REPO / "cryptarithm_guess_plan" / "data" / "indep_solvers"


def _dec_z3(syms: list, zmap: dict, rev: bool):
    if rev:
        syms = list(reversed(syms))
    v = z3.IntVal(0)
    for c in syms:
        v = v * 10 + zmap[c]
    return v


def _enc_constraints(raw, inv_syms: list, res_syms: list, rev: bool, sign_sym=None):
    cons = []
    if sign_sym and res_syms and str(res_syms[0]) == str(sign_sym):
        # negative: sign + body
        body = res_syms[1:]
        cons.append(raw < 0)
        raw_pos = -raw
    else:
        body = res_syms
        cons.append(raw >= 0)
        raw_pos = raw
    rlen = len(body)
    if rev:
        digits = list(reversed([int(d) for d in range(rlen)]))  # placeholder
    # encode raw_pos as exactly rlen digits mapped to body symbols
    s = z3.IntVal(0)
    for i, sym in enumerate(body):
        power = 10 ** (rlen - 1 - i)
        d = raw_pos / power % 10
        cons.append(d == zmap_digit(sym))  # wrong approach
    return cons


def discover_z3(prob: dict, gold: str, timeout_ms: int = 120000) -> tuple[dict | None, dict | None, dict, dict]:
    examples = prob["examples"]
    q = str(prob["question"])
    q_lv, q_op, q_rv = q[0:2], q[2], q[3:5]

    by_op: dict = {}
    for e in examples:
        iv, ov = str(e["input_value"]), str(e["output_value"])
        if len(iv) != 5:
            continue
        lv, op, rv = iv[0:2], iv[2], iv[3:5]
        by_op.setdefault(op, []).append((lv, rv, ov))

    concat_dirs: dict = {}
    for op, pairs in by_op.items():
        fwd = all(ov == lv + rv for lv, rv, ov in pairs)
        rev = all(ov == rv + lv and lv != rv for lv, rv, ov in pairs)
        if fwd:
            concat_dirs[op] = "fwd"
        elif rev:
            concat_dirs[op] = "rev"

    if q_op in concat_dirs:
        ans = (q_lv + q_rv) if concat_dirs[q_op] == "fwd" else (q_rv + q_lv)
        if ans == gold:
            return None, None, concat_dirs, {}
        return None, None, {}, {}

    # digit symbols
    op_chars = set(by_op.keys()) | {q_op}
    dig_syms: set[str] = set(q_lv + q_rv)
    for op, pairs in by_op.items():
        for lv, rv, ov in pairs:
            dig_syms.update(lv + rv)
            dig_syms.update(ov)
    dig_syms -= op_chars
    dig_syms = sorted(dig_syms)
    if len(dig_syms) > 10:
        return None, None, {}, {}

    tuples = []
    for op, pairs in by_op.items():
        for lv, rv, ov in pairs:
            if ov != lv + rv and ov != rv + lv:
                tuples.append((lv, op, rv, ov))
    tuples.append((q_lv, q_op, q_rv, gold))

    sign_chars: dict = {}
    operand_chars: set = set()
    for lv, op, rv, _ in tuples:
        operand_chars.update(lv + rv)
    for lv, op, rv, res in tuples:
        if res and res[0] == op and op not in operand_chars:
            sign_chars[op] = op

    ex_ops = sorted({op for _, op, _, _ in tuples if op != q_op})

    s = z3.Solver()
    s.set("timeout", timeout_ms)

    zmap = {sym: z3.Int(f"d_{sym}", 0, 9) for sym in dig_syms}
    if len(dig_syms) == 10:
        s.add(z3.Distinct([zmap[c] for c in dig_syms]))
    else:
        s.add(z3.Distinct([zmap[c] for c in dig_syms]))

    op_sem = {op: z3.Int(f"sem_{op}", 0, len(_CRYPTO_OPS) - 1) for op in ex_ops + [q_op]}
    op_rev_l = {op: z3.Bool(f"rl_{op}") for op in ex_ops + [q_op]}
    op_rev_r = {op: z3.Bool(f"rr_{op}") for op in ex_ops + [q_op]}
    op_rev_res = {op: z3.Bool(f"rres_{op}") for op in ex_ops + [q_op]}

    op_names = [name for name, _ in _CRYPTO_OPS]

    def apply_op(name: str, a, b):
        if name == "add":
            return a + b
        if name == "sub":
            return a - b
        if name == "abs_diff":
            return z3.If(a >= b, a - b, b - a)
        if name == "mul":
            return a * b
        if name == "xor":
            return a ^ b
        if name == "b_minus_a":
            return b - a
        if name == "concat_ab":
            return a * 100 + b
        if name == "concat_ba":
            return b * 100 + a
        return a + b  # fallback

    def encode(raw, res: str, rev_res: bool, sign=None):
        body = res[1:] if (sign and res and res[0] == sign) else res
        rlen = len(body)
        cons = []
        if sign and res and res[0] == sign:
            cons.append(raw < 0)
            raw_use = -raw
        else:
            cons.append(raw >= 0)
            raw_use = raw
        # digits of raw_use must match body (big-endian or rev)
        digits = []
        for i in range(rlen):
            power = 10 ** (rlen - 1 - i)
            digits.append((raw_use / power) % 10)
        if rev_res:
            digits = list(reversed(digits))
        for sym, dig_expr in zip(body, digits):
            cons.append(dig_expr == zmap[sym])
        return cons

    for lv, op, rv, res in tuples:
        sign = sign_chars.get(op)
        lv_v = _dec_z3(list(lv), zmap, False)  # will add rev via If
        # Simpler: brute force transforms outside z3
        pass

    return None, None, {}, {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    args = ap.parse_args()
    prob = json.loads((PROB_DIR / f"{args.id}.jsonl").read_text())
    print("not implemented yet", prob["id"])


if __name__ == "__main__":
    main()
