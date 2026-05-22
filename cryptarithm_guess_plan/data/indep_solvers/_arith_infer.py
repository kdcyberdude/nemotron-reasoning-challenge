"""Arithmetic bijection inference for 5-char cryptarithm puzzles."""
from __future__ import annotations

from collections import Counter
from itertools import product


OP_FUNCS = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "rev_sub": lambda a, b: b - a,
    "abs_diff": lambda a, b: abs(a - b),
    "mul": lambda a, b: a * b,
    "add+1": lambda a, b: a + b + 1,
    "add-1": lambda a, b: a + b - 1,
    "sub+1": lambda a, b: a - b + 1,
    "sub-1": lambda a, b: a - b - 1,
    "mul+1": lambda a, b: a * b + 1,
    "mul-1": lambda a, b: a * b - 1,
}
EX_SEMS = list(OP_FUNCS.keys())
TRANSFORMS = [
    (False, False, False),
    (True, True, False),
    (False, True, False),
    (False, False, True),
]


def _parse(examples: list, question: str) -> list[tuple[str, str, str, str]]:
    rows = []
    for e in examples:
        if isinstance(e, dict):
            inp, out = e["input_value"], e["output_value"]
        else:
            lhs, out = str(e).split("=", 1)
            inp = lhs.strip()
        if len(inp) != 5:
            continue
        rows.append((inp[0:2], inp[2], inp[3:5], out))
    return rows


def _dec(s: str, m: dict[str, int], rev: bool) -> int:
    ds = [m[c] for c in s]
    if rev:
        ds = ds[::-1]
    v = 0
    for d in ds:
        v = v * 10 + d
    return v


def _enc(v: int, inv: dict[int, str], rev: bool, drop_lz: bool, sign: str | None) -> str | None:
    if v < 0:
        if not sign:
            return None
        s = str(abs(v))
        if drop_lz:
            s = s.lstrip("0") or "0"
        if rev:
            s = s[::-1]
        try:
            body = "".join(inv[int(d)] for d in s)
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


def infer_arith(question: str, examples: list) -> str:
    if len(question) != 5:
        return ""
    rows = _parse(examples, question)
    if not rows:
        return ""

    chars = sorted({c for a, _op, b, res in rows for s in (a, b, res) for c in s})
    chars = sorted(set(chars) | set(question[0:2] + question[3:5]))
    if len(chars) > 10:
        return ""

    ex_ops = sorted({op for _a, op, _b, _res in rows})
    q_op = question[2]
    preds: Counter[str] = Counter()
    meta: dict[str, tuple] = {}

    for rev_ops, rev_res, drop_lz in TRANSFORMS:
        for choice in product(EX_SEMS, repeat=len(ex_ops)):
            op_sem = dict(zip(ex_ops, choice))
            mapping: dict[str, int] = {}
            used: set[int] = set()

            def constraints_hold() -> bool:
                for a, op, b, res in rows:
                    sem = op_sem[op]
                    sign = op if res and res[0] == op else None
                    body = res[1:] if sign else res
                    if not all(c in mapping for c in a + b + body):
                        continue
                    try:
                        raw = OP_FUNCS[sem](_dec(a, mapping, rev_ops), _dec(b, mapping, rev_ops))
                        inv = {v: k for k, v in mapping.items()}
                        if _enc(raw, inv, rev_res, drop_lz, sign) != res:
                            return False
                    except KeyError:
                        return False
                return True

            def assign(i: int) -> None:
                if preds and len(preds) > 200:
                    return
                if i == len(chars):
                    if not constraints_hold():
                        return
                    inv = {v: k for k, v in mapping.items()}
                    try:
                        qa = _dec(question[0:2], mapping, rev_ops)
                        qb = _dec(question[3:5], mapping, rev_ops)
                    except KeyError:
                        return
                    for qsem in EX_SEMS:
                        try:
                            raw = OP_FUNCS[qsem](qa, qb)
                        except Exception:
                            continue
                        sign = q_op if raw < 0 else None
                        pred = _enc(raw, inv, rev_res, drop_lz, sign)
                        if pred is not None:
                            preds[pred] += 1
                            meta[pred] = (dict(mapping), op_sem, rev_ops, rev_res, drop_lz, qsem)
                    return

                ch = chars[i]
                if ch in mapping:
                    assign(i + 1)
                    return
                for d in range(10):
                    if d in used:
                        continue
                    mapping[ch] = d
                    used.add(d)
                    assign(i + 1)
                    del mapping[ch]
                    used.discard(d)

            assign(0)

    if not preds:
        return ""
    return preds.most_common(1)[0][0]
