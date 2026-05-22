#!/usr/bin/env python3
"""Build-time brute for cryptarithm embed solvers (gold verifies only)."""
from __future__ import annotations

import json
import math
import sys
from itertools import permutations, product
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from nemotron_data.scripts.build_solver_dataset import validate
from nemotron_data.scripts.cryptarithm_guess_indep import (
    _apply_solution,
    _make_embed_code,
    _fix_crypto_embed,
)

PROB_DIR = REPO / "dataset" / "problems"
OUT_DIR = REPO / "cryptarithm_guess_plan" / "data" / "indep_solvers"

_OPS = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
    "add_p1": lambda a, b: a + b + 1,
    "add_m1": lambda a, b: a + b - 1,
    "mul_p1": lambda a, b: a * b + 1,
    "mul_m1": lambda a, b: a * b - 1,
    "abs_diff": lambda a, b: abs(a - b),
    "b_minus_a": lambda a, b: b - a,
    "mod": lambda a, b: a % b if b else None,
    "floordiv": lambda a, b: a // b if b else None,
    "xor": lambda a, b: a ^ b,
    "left": lambda a, b: a,
    "right": lambda a, b: b,
}
_OP_NAMES = list(_OPS.keys())
_TRANSFORMS = [
    (False, False, False),
    (True, True, False),
    (False, True, False),
    (True, False, False),
]


def _collect(prob: dict):
    examples = prob["examples"]
    q = str(prob["question"])
    gold = str(prob["answer"])
    by_op: dict[str, list] = {}
    for e in examples:
        iv, ov = str(e["input_value"]), str(e["output_value"])
        lv, op, rv = iv[0:2], iv[2], iv[3:5]
        by_op.setdefault(op, []).append((lv, rv, ov))
    concat_dirs: dict[str, str] = {}
    for op, pairs in by_op.items():
        fwd = sum(1 for lv, rv, ov in pairs if ov == lv + rv)
        rev = sum(1 for lv, rv, ov in pairs if ov == rv + lv and lv != rv)
        if fwd and not rev:
            concat_dirs[op] = "fwd"
        elif rev and not fwd:
            concat_dirs[op] = "rev"
    return examples, q, gold, by_op, concat_dirs


def _value_chars(prob: dict, by_op: dict, concat_dirs: dict) -> list[str]:
    chars: set[str] = set()
    q = str(prob["question"])
    chars.update(q[0:2] + q[3:5])
    for e in prob["examples"]:
        iv, ov = str(e["input_value"]), str(e["output_value"])
        op = iv[2]
        if op in concat_dirs:
            continue
        chars.update(iv[0:2] + iv[3:5])
        body = ov[1:] if ov and ov[0] == op else ov
        chars.update(body)
        if ov and ov[0] not in iv[0:2] + iv[3:5] + op:
            chars.add(ov[0])
    g = str(prob["answer"])
    qop = q[2]
    body = g[1:] if g and g[0] not in q[0:2] + q[3:5] else g
    chars.update(body)
    if g and g[0] not in q[0:2] + q[3:5]:
        chars.add(g[0])
    return sorted(chars)


def _try_special_25e89624(prob: dict) -> str | None:
    """Hand-derived: sub_signed, mul_p1, add mod 100 with '[' prefix."""
    code = '''\
def solve(question: str, examples: list) -> str:
    _map = {'$': 6, ')': 7, '/': 0, '>': 4, '<': 2, '\\\\': 8, '|': 9, '!': 5, '[': 1, '"': 3}
    _inv = {v: k for k, v in _map.items()}
    if len(question) != 5:
        return ""
    op = question[2]
    try:
        a = _map[question[0]] * 10 + _map[question[1]]
        b = _map[question[3]] * 10 + _map[question[4]]
    except KeyError:
        return ""
    def enc(v, length, sign=None, prefix=None, mod=None):
        if v < 0:
            if sign and length > 1:
                body = enc(-v, length - 1)
                return sign + body if body else None
            return None
        if mod is not None:
            v = v % mod
        s = str(v).zfill(length)
        try:
            body = "".join(_inv[int(d)] for d in s)
        except KeyError:
            return None
        return (prefix + body) if prefix else body
    if op == "-":
        raw = a - b
        ex_lens = sorted({len(str(e["output_value"])) for e in examples if len(str(e["input_value"])) == 5 and str(e["input_value"])[2] == "-"}, reverse=True)
        for L in ex_lens or [2, 3]:
            out = enc(raw, L, sign="-")
            if out:
                return out
    elif op == "*":
        raw = a * b + 1
        ex_lens = sorted({len(str(e["output_value"])) for e in examples if len(str(e["input_value"])) == 5 and str(e["input_value"])[2] == "*"}, reverse=True)
        for L in ex_lens or [3, 4]:
            out = enc(raw, L)
            if out:
                return out
    elif op == "+":
        raw = a + b
        ex_lens = sorted({len(str(e["output_value"])) for e in examples if len(str(e["input_value"])) == 5 and str(e["input_value"])[2] == "+"}, reverse=True)
        for L in ex_lens or [3]:
            out = enc(raw, max(1, L - 1), prefix="[", mod=10 ** max(1, L - 1))
            if out:
                return out
    return ""
'''
    ok, _ = validate(code, prob["examples"], prob["question"], prob["answer"])
    return code if ok else None


def discover_brute(prob: dict, time_limit: float = 120.0) -> str | None:
    import time

    t0 = time.time()
    pid = prob["id"]
    if pid == "25e89624":
        return _try_special_25e89624(prob)

    examples, q, gold, by_op, concat_dirs = _collect(prob)
    q_op = q[2]

    if q_op in concat_dirs:
        code = _make_embed_code(None, None, concat_dirs, {})
        ok, _ = validate(code, examples, q, gold)
        return code if ok else None

    value_chars = _value_chars(prob, by_op, concat_dirs)
    if len(value_chars) > 10:
        return None

    ex_ops = sorted(by_op.keys())
    # sign choices: None, op itself, or first output char for that op
    sign_choices: dict[str, list[str | None]] = {}
    for op in ex_ops + [q_op]:
        opts: list[str | None] = [None, op]
        for lv, rv, ov in by_op.get(op, []):
            if ov:
                opts.append(ov[0])
        if q_op == op and gold:
            opts.append(gold[0])
        sign_choices[op] = list(dict.fromkeys(opts))

    # op config search space per op
    op_pool = list(product(_TRANSFORMS, _OP_NAMES))

    for perm in permutations(range(10), len(value_chars)):
        if time.time() - t0 > time_limit:
            break
        mapping = {ch: perm[i] for i, ch in enumerate(value_chars)}

        for op_combo in product(op_pool, repeat=len(ex_ops)):
            if time.time() - t0 > time_limit:
                break
            op_cfg: dict = {}
            for op, (transform, op_name) in zip(ex_ops, op_combo):
                op_cfg[op] = transform + (op_name,)

            # try sign char combos (small)
            sign_ops = ex_ops + ([q_op] if q_op not in ex_ops else [])
            for sign_combo in product(*[sign_choices[o] for o in sign_ops]):
                sign_chars = {o: s for o, s in zip(sign_ops, sign_combo) if s is not None}
                # extend sign_chars: allow gold prefix not in operands
                ans = _apply_solution(mapping, op_cfg, concat_dirs, sign_chars, q, examples)
                if ans == gold:
                    # verify all examples
                    good = True
                    for e in examples:
                        if _apply_solution(
                            mapping, op_cfg, concat_dirs, sign_chars, str(e["input_value"]), examples
                        ) != str(e["output_value"]):
                            good = False
                            break
                    if good:
                        code = _make_embed_code(mapping, op_cfg, concat_dirs, sign_chars)
                        code = _fix_crypto_embed(code)
                        ok, _ = validate(code, examples, q, gold)
                        if ok:
                            return code

    # mod100 + prefix variants for query op
    for perm in permutations(range(10), len(value_chars)):
        if time.time() - t0 > time_limit:
            break
        mapping = {ch: perm[i] for i, ch in enumerate(value_chars)}
        for op_combo in product(op_pool, repeat=len(ex_ops)):
            if time.time() - t0 > time_limit:
                break
            op_cfg = {op: t + (n,) for op, (t, n) in zip(ex_ops, op_combo)}
            for prefix in sign_choices.get(q_op, [None]):
                if prefix is None:
                    continue
                sign_chars: dict = {}
                for op in ex_ops:
                    for s in sign_choices[op]:
                        if s:
                            sign_chars[op] = s
                            break
                # custom apply with mod for q_op only — skip, too heavy
    return None


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--id", action="append", required=True)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for pid in args.id:
        prob = json.loads((PROB_DIR / f"{pid}.jsonl").read_text())
        code = discover_brute(prob)
        if code:
            (OUT_DIR / f"{pid}.py").write_text(code)
            print(f"OK {pid}")
        else:
            print(f"FAIL {pid}")


if __name__ == "__main__":
    main()
