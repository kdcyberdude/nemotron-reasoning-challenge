"""Shared cryptarithm inference (imported by per-id solvers)."""
from __future__ import annotations

import os
import sys
import time
from collections import Counter, defaultdict
from itertools import product

# Repo root: cryptarithm_guess_plan/data/indep_solvers -> nemotron
_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
_CRYPTO = os.path.join(_REPO, "nemotron_data", "crypto_solver")
for _p in (_REPO, _CRYPTO):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from solver_v15 import (  # noqa: E402
    RULES,
    csp_check_fixed,
    find_per_op_solutions,
    joint_verify,
    mappings_compatible,
)


def _parse_examples(examples: list) -> list[tuple]:
    out = []
    for e in examples:
        if isinstance(e, dict):
            inp, rhs = e["input_value"], e["output_value"]
        else:
            s = str(e)
            lhs, rhs = s.split("=", 1)
            inp, rhs = lhs.strip(), rhs.strip()
        if len(inp) != 5:
            continue
        out.append((inp[0], inp[1], inp[2], inp[3], inp[4], tuple(rhs)))
    return out


def _apply_rule(mapping: dict, inv: dict, op_rules: dict, inp: str) -> str | None:
    op = inp[2]
    if op not in op_rules:
        return None
    try:
        d0 = mapping[inp[0]]
        d1 = mapping[inp[1]]
        d3 = mapping[inp[3]]
        d4 = mapping[inp[4]]
    except KeyError:
        return None
    _, rfn = op_rules[op]
    try:
        r = rfn(d0, d1, d3, d4, op)
    except Exception:
        return None
    if r is None:
        return None
    parts = []
    for x in r:
        if isinstance(x, str):
            parts.append(x)
        else:
            parts.append(inv.get(x))
    if any(p is None for p in parts):
        return None
    return "".join(parts)


def _infer_v15(question: str, examples: list, budget: float = 45.0) -> str | None:
    parsed = _parse_examples(examples)
    if len(question) != 5 or not parsed:
        return None

    t0 = time.time()
    deadline = t0 + budget

    by_op: dict[str, list] = defaultdict(list)
    for ex in parsed:
        by_op[ex[2]].append((ex[0], ex[1], ex[3], ex[4], ex[5]))

    phase1_deadline = t0 + budget * 0.5
    per_op = find_per_op_solutions(by_op, RULES, phase1_deadline, max_solutions=80)
    op_list = list(by_op.keys())
    if any(len(per_op.get(op, [])) == 0 for op in op_list):
        return None

    op_sol_lists = [per_op[op] for op in op_list]
    q_op = question[2]

    for combo in product(*op_sol_lists):
        if time.time() > deadline:
            break
        maps = [c[2] for c in combo]
        combined = mappings_compatible(maps)
        if combined is None:
            continue
        op_rules = {op_list[i]: (combo[i][0], combo[i][1]) for i in range(len(op_list))}
        if not joint_verify(parsed, combined, op_rules):
            continue

        inv = {v: k for k, v in combined.items()}
        if q_op in op_rules:
            ans = _apply_rule(combined, inv, op_rules, question)
            if ans is not None:
                return ans

        # Query op unseen in examples: search any rule consistent with examples + this mapping
        d0, d1, d3, d4 = combined[question[0]], combined[question[1]], combined[question[3]], combined[question[4]]
        q_lens = sorted({len(ex[5]) for ex in parsed if ex[2] == q_op}, reverse=True)
        if not q_lens:
            q_lens = sorted({len(ex[5]) for ex in parsed}, reverse=True)
        for rname, rfn in RULES:
            if time.time() > deadline:
                break
            try:
                r = rfn(d0, d1, d3, d4, q_op)
            except Exception:
                continue
            if r is None:
                continue
            n_sym = sum(1 for x in r if isinstance(x, str))
            n_dig = len(r) - n_sym
            if len(r) not in q_lens and q_lens:
                continue
            parts = []
            ok = True
            for x in r:
                if isinstance(x, str):
                    parts.append(x)
                else:
                    if x not in inv:
                        ok = False
                        break
                    parts.append(inv[x])
            if ok:
                return "".join(parts)
    return None


# Arithmetic fallback (Z3-style brute for n<=10 symbols)
_OP_FUNCS = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "abs_diff": lambda a, b: abs(a - b),
    "rev_sub": lambda a, b: b - a,
    "mul": lambda a, b: a * b,
    "add+1": lambda a, b: a + b + 1,
    "add-1": lambda a, b: a + b - 1,
    "sub+1": lambda a, b: a - b + 1,
    "sub-1": lambda a, b: a - b - 1,
    "mul+1": lambda a, b: a * b + 1,
    "mul-1": lambda a, b: a * b - 1,
}
_EX_SEMS = ["add", "sub", "rev_sub", "abs_diff", "mul", "add+1", "add-1", "mul+1", "mul-1"]
_TRANSFORMS = [(False, False, False), (True, True, False), (False, True, False), (False, False, True)]


def _dec(s: str, mapping: dict, rev: bool) -> int:
    ds = [mapping[c] for c in s]
    if rev:
        ds = ds[::-1]
    v = 0
    for d in ds:
        v = v * 10 + d
    return v


def _enc(v: int, inv: dict, rev: bool, drop_lz: bool, sign: str | None) -> str | None:
    if v < 0:
        if sign is None:
            return None
        mag = abs(v)
        s = str(mag)
        if drop_lz:
            s = s.lstrip("0") or "0"
        if rev:
            s = s[::-1]
        try:
            body = "".join(inv[d] for d in map(int, s))
        except KeyError:
            return None
        return sign + body
    s = str(v)
    if drop_lz:
        s = s.lstrip("0") or "0"
    if rev:
        s = s[::-1]
    try:
        return "".join(inv[int(d)] for d in s)
    except KeyError:
        return None


def _infer_arith(question: str, examples: list, budget: float = 20.0) -> str | None:
    parsed = _parse_examples(examples)
    if len(question) != 5 or not parsed:
        return None
    chars = sorted({c for ex in parsed for part in (ex[0], ex[1], ex[3], ex[4], "".join(ex[5])) for c in part})
    if len(chars) > 10:
        return None

    ex_ops = sorted({ex[2] for ex in parsed})
    q_op = question[2]
    t0 = time.time()
    preds: Counter[str] = Counter()

    for rev_ops, rev_res, drop_lz in _TRANSFORMS:
        if time.time() - t0 > budget:
            break
        for choice in product(_EX_SEMS, repeat=len(ex_ops)):
            if time.time() - t0 > budget:
                break
            op_sem = dict(zip(ex_ops, choice))
            mapping: dict[str, int] = {}
            used: set[int] = set()

            def fits_all() -> bool:
                for s0, s1, op, s3, s4, rs in parsed:
                    if op not in op_sem:
                        return False
                    try:
                        a = _dec(s0 + s1, mapping, rev_ops) if False else _dec(s0 + s1, mapping, rev_ops)
                        # operands are 2-char strings s0+s1 as concat... use _dec on two-char
                        a = _dec(s0 + s1, mapping, rev_ops) if len(s0) == 2 else None
                    except KeyError:
                        return False
                return True

            def try_ex(idx: int) -> bool:
                if idx == len(parsed):
                    try:
                        qa = _dec(question[0:2], mapping, rev_ops)
                        qb = _dec(question[3:5], mapping, rev_ops)
                    except KeyError:
                        return False
                    inv = {v: k for k, v in mapping.items()}
                    for qsem in _EX_SEMS:
                        fn = _OP_FUNCS[qsem]
                        try:
                            raw = fn(qa, qb)
                        except Exception:
                            continue
                        sign = q_op if raw < 0 else None
                        pred = _enc(raw, inv, rev_res, drop_lz, sign)
                        if pred is not None:
                            preds[pred] += 1
                    return True
                s0, s1, op, s3, s4, rs = parsed[idx]
                sem = op_sem[op]
                fn = _OP_FUNCS[sem]
                rs_body = rs[1:] if rs and rs[0] == op else rs
                sign = op if rs and rs[0] == op else None

                unassigned = [c for c in s0 + s1 + s3 + s4 + "".join(rs_body) if c not in mapping]
                if not unassigned:
                    try:
                        a = _dec(s0 + s1, mapping, rev_ops)
                        b = _dec(s3 + s4, mapping, rev_ops)
                        raw = fn(a, b)
                        pred = _enc(raw, {v: k for k, v in mapping.items()}, rev_res, drop_lz, sign)
                        if pred != "".join(rs):
                            return False
                    except KeyError:
                        return False
                    return try_ex(idx + 1)

                ch = unassigned[0]
                for d in range(10):
                    if d in used:
                        continue
                    mapping[ch] = d
                    used.add(d)
                    ok = True
                    try:
                        a = _dec(s0 + s1, mapping, rev_ops)
                        b = _dec(s3 + s4, mapping, rev_ops)
                        raw = fn(a, b)
                        pred = _enc(raw, {v: k for k, v in mapping.items()}, rev_res, drop_lz, sign)
                        if pred != "".join(rs):
                            ok = False
                    except KeyError:
                        ok = False
                    if ok and try_ex(idx + 1):
                        return True
                    del mapping[ch]
                    used.discard(d)
                return False

            try_ex(0)

    if not preds:
        return None
    return preds.most_common(1)[0][0]


def infer_crypto(question: str, examples: list, budget: float = 50.0) -> str:
    if len(question) != 5:
        return ""
    ans = _infer_v15(question, examples, budget=budget * 0.75)
    if ans is not None:
        return ans
    ans = _infer_arith(question, examples, budget=budget * 0.25)
    return ans or ""
