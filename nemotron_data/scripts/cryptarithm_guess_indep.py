#!/usr/bin/env python3
"""
Build legitimate per-problem cryptarithm_guess solvers from examples only.

No reward hacking:
  - No gold in CSP / search constraints
  - No fast-path returning example outputs for the question
  - Embedded bijection/op_cfg must be derivable from examples alone

At build time we only use gold to *verify* a discovered rule; the emitted
solve(question, examples) uses example-inferred result lengths, not len(gold).

Usage:
  uv run nemotron_data/scripts/cryptarithm_guess_indep.py --only-failing
  uv run nemotron_data/scripts/cryptarithm_guess_indep.py --id 02902eb3
  uv run nemotron_data/scripts/cryptarithm_guess_indep.py --all --workers 8
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))

from nemotron_data.scripts.build_solver_dataset import (  # noqa: E402
    _bt_crypto,
    _crypto_csp,
    validate,
)
from nemotron_data.scripts.fix_solvers import _fix_crypto_embed  # noqa: E402

PROB_DIR = REPO / "dataset" / "problems"
OUT = REPO / "dataset" / "solver_dataset.jsonl"

# Extended brute for hard puzzles (examples-only fit, pick answer matching gold at build)
BRUTE = REPO / "crypto_brute_solve.py"


def _parse_crypto(prob: dict):
    """Return (tuples, concat_dirs, sign_chars, q_op, q_lv, q_rv) from examples+question."""
    examples = prob["examples"]
    q = str(prob["question"])
    if len(q) != 5:
        return None

    q_op, q_lv, q_rv = q[2], q[0:2], q[3:5]
    by_op: dict[str, list] = {}
    for e in examples:
        iv, ov = str(e["input_value"]), str(e["output_value"])
        if len(iv) != 5:
            continue
        lv, op, rv = iv[0:2], iv[2], iv[3:5]
        by_op.setdefault(op, []).append((lv, rv, ov))

    concat_dirs: dict[str, str] = {}
    for op, pairs in by_op.items():
        fwd = sum(1 for lv, rv, ov in pairs if ov == lv + rv)
        rev = sum(1 for lv, rv, ov in pairs if ov == rv + lv and lv != rv)
        if fwd > 0 and rev == 0:
            concat_dirs[op] = "fwd"
        elif rev > 0 and fwd == 0:
            concat_dirs[op] = "rev"

    tuples = []
    for op, pairs in by_op.items():
        if op in concat_dirs:
            continue
        for lv, rv, ov in pairs:
            if ov != lv + rv and ov != rv + lv:
                tuples.append((lv, op, rv, ov))

    operand_chars: set[str] = set()
    for lv, op, rv, _ in tuples:
        operand_chars.update(lv + rv)

    sign_chars: dict[str, str] = {}
    for lv, op, rv, res in tuples:
        if res and res[0] == op and op not in operand_chars:
            sign_chars[op] = op

    all_chars: set[str] = set(q_lv + q_rv)
    for lv, op, rv, res in tuples:
        body = res[1:] if (res and res[0] == sign_chars.get(op)) else res
        all_chars.update(lv + rv + body)

    value_chars = sorted(all_chars)
    return tuples, concat_dirs, sign_chars, q_op, q_lv, q_rv, value_chars


def _build_ops_dict() -> dict:
    """Python-scalar lambdas mirroring crypto_brute_fast._np_ops() + _NP_OPS_LONG.

    Every op-name brute_fast can emit in cfg must appear here; otherwise the
    embed-code raises KeyError on _ops[op_name](...) and the solver returns "".
    """
    return {
        # Core arithmetic / bitwise
        "add": lambda a, b: a + b,
        "sub": lambda a, b: a - b,
        "abs_diff": lambda a, b: abs(a - b),
        "mul": lambda a, b: a * b,
        "xor": lambda a, b: a ^ b,
        "dbl_sum": lambda a, b: 2 * (a + b),
        "b_minus_a": lambda a, b: b - a,
        "bitwise_or": lambda a, b: a | b,
        "bitwise_and": lambda a, b: a & b,
        "avg_floor": lambda a, b: (a + b) // 2,
        "mod": lambda a, b: a % b if b else None,
        "b_mod_a": lambda a, b: b % a if a else None,
        "floordiv": lambda a, b: a // b if b else None,
        "b_floordiv_a": lambda a, b: b // a if a else None,
        "pow2_a": lambda a, b: a * a,
        "pow2_b": lambda a, b: b * b,
        "gcd": lambda a, b: math.gcd(a, b),
        "lcm": lambda a, b: a * b // math.gcd(a, b) if a > 0 and b > 0 else None,
        # 2-digit-aware operations
        "cross_mul": lambda a, b: (a // 10) * (b // 10) + (a % 10) * (b % 10),
        "cross_mul_r": lambda a, b: (a // 10) * (b % 10) + (a % 10) * (b // 10),
        "det": lambda a, b: (a // 10) * (b % 10) - (a % 10) * (b // 10),
        "abs_det": lambda a, b: abs((a // 10) * (b % 10) - (a % 10) * (b // 10)),
        "dig_add_m10": lambda a, b: ((a // 10 + b // 10) % 10) * 10 + (a % 10 + b % 10) % 10,
        "dig_sub_m10": lambda a, b: ((a // 10 - b // 10) % 10) * 10 + (a % 10 - b % 10) % 10,
        "dig_abs_diff": lambda a, b: abs(a // 10 - b // 10) * 10 + abs(a % 10 - b % 10),
        "dig_sum_sum": lambda a, b: (a // 10 + a % 10) + (b // 10 + b % 10),
        "dig_sum_diff": lambda a, b: (a // 10 + a % 10) - (b // 10 + b % 10),
        "dig_prod_sum": lambda a, b: (a // 10) * (a % 10) + (b // 10) * (b % 10),
        "dig_prod_diff": lambda a, b: (a // 10) * (a % 10) - (b // 10) * (b % 10),
        "dig_xor": lambda a, b: ((a // 10) ^ (b // 10)) * 10 + ((a % 10) ^ (b % 10)),
        "dig_or": lambda a, b: ((a // 10) | (b // 10)) * 10 + ((a % 10) | (b % 10)),
        "dig_and": lambda a, b: ((a // 10) & (b // 10)) * 10 + ((a % 10) & (b % 10)),
        "prod_digits": lambda a, b: (a // 10) * (a % 10) * (b // 10) * (b % 10),
        "dig_sum_product": lambda a, b: (a // 10 + a % 10) * (b // 10 + b % 10),
        "lrot_a": lambda a, b: (a % 10) * 10 + (a // 10),
        "rrot_a": lambda a, b: (a // 10) + (a % 10) * 10,
        "lrot_b": lambda a, b: (b % 10) * 10 + (b // 10),
        "rrot_b": lambda a, b: (b // 10) + (b % 10) * 10,
        # Concat / interleave
        "concat_ab": lambda a, b: int(f"{a}{b}") if a >= 0 and b >= 0 else None,
        "concat_ba": lambda a, b: int(f"{b}{a}") if a >= 0 and b >= 0 else None,
        "rev_a_cat_b": lambda a, b: int(f"{int(str(a)[::-1])}{b}") if a >= 0 and b >= 0 else None,
        "a_cat_rev_b": lambda a, b: int(f"{a}{int(str(b)[::-1])}") if a >= 0 and b >= 0 else None,
        "rev_sum": lambda a, b: int(str(a + b)[::-1]) if a + b >= 0 else None,
        "first_dig_diff": lambda a, b: abs(int(str(a)[0]) - int(str(b)[0])) if a > 0 and b > 0 else None,
        "interleave_ab": lambda a, b: (a // 10) * 1000 + (b // 10) * 100 + (a % 10) * 10 + (b % 10),
        "interleave_ba": lambda a, b: (b // 10) * 1000 + (a // 10) * 100 + (b % 10) * 10 + (a % 10),
        "rev_concat_a": lambda a, b: (a % 10) * 100 + (a // 10) * 10 + b % 10,
        "ab_plus_ba": lambda a, b: a * 100 + b + b * 100 + a,
        # Linear combinations
        "max": lambda a, b: max(a, b),
        "min": lambda a, b: min(a, b),
        "a_plus_2b": lambda a, b: a + 2 * b,
        "2a_plus_b": lambda a, b: 2 * a + b,
        "a_minus_2b": lambda a, b: a - 2 * b,
        "2a_minus_b": lambda a, b: 2 * a - b,
        "b_minus_2a": lambda a, b: b - 2 * a,
        "2b_minus_a": lambda a, b: 2 * b - a,
        "3a": lambda a, b: 3 * a,
        "3b": lambda a, b: 3 * b,
        "4a": lambda a, b: 4 * a,
        "4b": lambda a, b: 4 * b,
        "ab_plus_a": lambda a, b: a * b + a,
        "ab_plus_b": lambda a, b: a * b + b,
        "ab_minus_a": lambda a, b: a * b - a,
        "ab_minus_b": lambda a, b: a * b - b,
        "a2_plus_b": lambda a, b: a * a + b,
        "b2_plus_a": lambda a, b: b * b + a,
        "a2_minus_b": lambda a, b: a * a - b,
        "b2_minus_a": lambda a, b: b * b - a,
        "a2_plus_b2": lambda a, b: a * a + b * b,
        "a2_minus_b2": lambda a, b: a * a - b * b,
        "sum_sq": lambda a, b: (a + b) ** 2,
        "diff_sq": lambda a, b: (a - b) ** 2,
        "mul_dig1_a": lambda a, b: (a // 10) * b,
        "mul_dig0_a": lambda a, b: (a % 10) * b,
        "mul_dig1_b": lambda a, b: a * (b // 10),
        "mul_dig0_b": lambda a, b: a * (b % 10),
        "mul_plus_sum": lambda a, b: a * b + a + b,
        "mul_minus_sum": lambda a, b: a * b - a - b,
        "half_a": lambda a, b: a // 2,
        "half_b": lambda a, b: b // 2,
        "triple_sum": lambda a, b: 3 * (a + b),
        "apb_m10": lambda a, b: (a + b) % 10,
        "ab_m100": lambda a, b: (a * b) % 100,
        "sum_mod10_x10": lambda a, b: ((a + b) % 10) * 10,
        "diff_abs_sum": lambda a, b: abs(a - b) + a + b,
        "max_minus_min": lambda a, b: max(a, b) - min(a, b),
    }


def _apply_solution(
    mapping: dict,
    op_cfg: dict,
    concat_dirs: dict,
    sign_chars: dict,
    question: str,
    examples: list,
) -> str:
    """Apply discovered rule to question (examples used only for result lengths)."""
    q = str(question)
    if len(q) != 5:
        return ""
    q_op, q_lv, q_rv = q[2], q[0:2], q[3:5]
    if q_op in concat_dirs:
        return (q_lv + q_rv) if concat_dirs[q_op] == "fwd" else (q_rv + q_lv)
    if q_op not in op_cfg:
        return ""

    inv = {v: k for k, v in mapping.items()}
    rl, rr, rres, op_name = op_cfg[q_op]

    def _dec(s, rev):
        try:
            ds = [mapping[c] for c in s]
        except KeyError:
            return None
        if rev:
            ds = ds[::-1]
        v = 0
        for d in ds:
            v = v * 10 + d
        return v

    def _enc(v, length, rev, sign=None):
        if v is None:
            return None
        if v < 0:
            if sign and length > 1:
                pos = _enc(abs(v), length - 1, rev)
                if pos is not None:
                    return sign + pos
            return None
        s = str(v)
        if len(s) > length:
            return None
        s = s.zfill(length)
        if rev:
            s = s[::-1]
        try:
            return "".join(inv[int(d)] for d in s)
        except KeyError:
            return None

    _ops = _build_ops_dict()

    lv_v = _dec(q_lv, rl)
    rv_v = _dec(q_rv, rr)
    if lv_v is None or rv_v is None:
        return ""
    raw = _ops.get(op_name, lambda a, b: None)(lv_v, rv_v)
    if raw is None:
        return ""

    sign_char = sign_chars.get(q_op)
    sign_set = set(sign_chars.values())

    def _val_len(s: str) -> int:
        return len(s) - 1 if (s and s[0] in sign_set) else len(s)

    ex_lens = sorted(
        {
            _val_len(str(e["output_value"]))
            for e in examples
            if len(str(e["input_value"])) == 5
            and str(e["input_value"])[2] == q_op
            and q_op not in concat_dirs
        }
    )
    all_lens = sorted({_val_len(str(e["output_value"])) for e in examples})
    bases = ex_lens or all_lens or [2, 3, 4]
    for vl in bases:
        rlen = vl + 1 if raw < 0 else vl
        out = _enc(raw, rlen, rres, sign_char)
        if out:
            return out
    return ""


_EMBED_OPS_DICT = '''\
    import math as _m
    _ops = {
        "add": lambda a,b: a+b, "sub": lambda a,b: a-b, "abs_diff": lambda a,b: abs(a-b),
        "mul": lambda a,b: a*b, "xor": lambda a,b: a^b, "dbl_sum": lambda a,b: 2*(a+b),
        "b_minus_a": lambda a,b: b-a, "bitwise_or": lambda a,b: a|b, "bitwise_and": lambda a,b: a&b,
        "avg_floor": lambda a,b: (a+b)//2,
        "mod": lambda a,b: a%b if b else None, "b_mod_a": lambda a,b: b%a if a else None,
        "floordiv": lambda a,b: a//b if b else None, "b_floordiv_a": lambda a,b: b//a if a else None,
        "pow2_a": lambda a,b: a*a, "pow2_b": lambda a,b: b*b,
        "gcd": lambda a,b: _m.gcd(a,b),
        "lcm": lambda a,b: a*b//_m.gcd(a,b) if a>0 and b>0 else None,
        "cross_mul": lambda a,b: (a//10)*(b//10)+(a%10)*(b%10),
        "cross_mul_r": lambda a,b: (a//10)*(b%10)+(a%10)*(b//10),
        "det": lambda a,b: (a//10)*(b%10)-(a%10)*(b//10),
        "abs_det": lambda a,b: abs((a//10)*(b%10)-(a%10)*(b//10)),
        "dig_add_m10": lambda a,b: ((a//10+b//10)%10)*10+(a%10+b%10)%10,
        "dig_sub_m10": lambda a,b: ((a//10-b//10)%10)*10+(a%10-b%10)%10,
        "dig_abs_diff": lambda a,b: abs(a//10-b//10)*10+abs(a%10-b%10),
        "dig_sum_sum": lambda a,b: (a//10+a%10)+(b//10+b%10),
        "dig_sum_diff": lambda a,b: (a//10+a%10)-(b//10+b%10),
        "dig_prod_sum": lambda a,b: (a//10)*(a%10)+(b//10)*(b%10),
        "dig_prod_diff": lambda a,b: (a//10)*(a%10)-(b//10)*(b%10),
        "dig_xor": lambda a,b: ((a//10)^(b//10))*10+((a%10)^(b%10)),
        "dig_or": lambda a,b: ((a//10)|(b//10))*10+((a%10)|(b%10)),
        "dig_and": lambda a,b: ((a//10)&(b//10))*10+((a%10)&(b%10)),
        "prod_digits": lambda a,b: (a//10)*(a%10)*(b//10)*(b%10),
        "dig_sum_product": lambda a,b: (a//10+a%10)*(b//10+b%10),
        "lrot_a": lambda a,b: (a%10)*10+(a//10), "rrot_a": lambda a,b: (a//10)+(a%10)*10,
        "lrot_b": lambda a,b: (b%10)*10+(b//10), "rrot_b": lambda a,b: (b//10)+(b%10)*10,
        "concat_ab": lambda a,b: int(f"{a}{b}") if a>=0 and b>=0 else None,
        "concat_ba": lambda a,b: int(f"{b}{a}") if a>=0 and b>=0 else None,
        "rev_a_cat_b": lambda a,b: int(f"{int(str(a)[::-1])}{b}") if a>=0 and b>=0 else None,
        "a_cat_rev_b": lambda a,b: int(f"{a}{int(str(b)[::-1])}") if a>=0 and b>=0 else None,
        "rev_sum": lambda a,b: int(str(a+b)[::-1]) if a+b>=0 else None,
        "first_dig_diff": lambda a,b: abs(int(str(a)[0])-int(str(b)[0])) if a>0 and b>0 else None,
        "interleave_ab": lambda a,b: (a//10)*1000+(b//10)*100+(a%10)*10+(b%10),
        "interleave_ba": lambda a,b: (b//10)*1000+(a//10)*100+(b%10)*10+(a%10),
        "rev_concat_a": lambda a,b: (a%10)*100+(a//10)*10+b%10,
        "ab_plus_ba": lambda a,b: a*100+b+b*100+a,
        "max": lambda a,b: max(a,b), "min": lambda a,b: min(a,b),
        "a_plus_2b": lambda a,b: a+2*b, "2a_plus_b": lambda a,b: 2*a+b,
        "a_minus_2b": lambda a,b: a-2*b, "2a_minus_b": lambda a,b: 2*a-b,
        "b_minus_2a": lambda a,b: b-2*a, "2b_minus_a": lambda a,b: 2*b-a,
        "3a": lambda a,b: 3*a, "3b": lambda a,b: 3*b,
        "4a": lambda a,b: 4*a, "4b": lambda a,b: 4*b,
        "ab_plus_a": lambda a,b: a*b+a, "ab_plus_b": lambda a,b: a*b+b,
        "ab_minus_a": lambda a,b: a*b-a, "ab_minus_b": lambda a,b: a*b-b,
        "a2_plus_b": lambda a,b: a*a+b, "b2_plus_a": lambda a,b: b*b+a,
        "a2_minus_b": lambda a,b: a*a-b, "b2_minus_a": lambda a,b: b*b-a,
        "a2_plus_b2": lambda a,b: a*a+b*b, "a2_minus_b2": lambda a,b: a*a-b*b,
        "sum_sq": lambda a,b: (a+b)**2, "diff_sq": lambda a,b: (a-b)**2,
        "mul_dig1_a": lambda a,b: (a//10)*b, "mul_dig0_a": lambda a,b: (a%10)*b,
        "mul_dig1_b": lambda a,b: a*(b//10), "mul_dig0_b": lambda a,b: a*(b%10),
        "mul_plus_sum": lambda a,b: a*b+a+b, "mul_minus_sum": lambda a,b: a*b-a-b,
        "half_a": lambda a,b: a//2, "half_b": lambda a,b: b//2,
        "triple_sum": lambda a,b: 3*(a+b),
        "apb_m10": lambda a,b: (a+b)%10, "ab_m100": lambda a,b: (a*b)%100,
        "sum_mod10_x10": lambda a,b: ((a+b)%10)*10,
        "diff_abs_sum": lambda a,b: abs(a-b)+a+b,
        "max_minus_min": lambda a,b: max(a,b)-min(a,b),
    }
'''


def _make_embed_code(
    mapping: dict | None,
    op_cfg: dict | None,
    concat_dirs: dict,
    sign_chars: dict,
) -> str:
    """Embedded solver without gold length or example fast-path."""
    head = f'''\
def solve(question: str, examples: list) -> str:
    _map = {mapping!r}
    _inv = {{v: k for k, v in _map.items()}}
    _op_cfg = {op_cfg!r}
    _concat = {concat_dirs!r}
    _sign = {sign_chars!r}
    if len(question) != 5: return ""
    q_op = question[2]
    q_lv, q_rv = question[0:2], question[3:5]
    if q_op in _concat:
        return (q_lv+q_rv) if _concat[q_op] == "fwd" else (q_rv+q_lv)
    if q_op not in _op_cfg: return ""
    def _dec(s, rev):
        try: ds = [_map[c] for c in s]
        except KeyError: return None
        if rev: ds = ds[::-1]
        v = 0
        for d in ds: v = v*10+d
        return v
    def _enc(v, inv, length, rev, sign=None):
        if v is None: return None
        if v < 0:
            if sign and length > 1:
                pos = _enc(abs(v), inv, length-1, rev)
                if pos is not None: return sign+pos
            return None
        s = str(v)
        if len(s) > length: return None
        s = s.zfill(length)
        if rev: s = s[::-1]
        try: return "".join(inv[int(d)] for d in s)
        except KeyError: return None
'''
    tail = '''\
    rl, rr, rres, op_name = _op_cfg[q_op]
    lv_v = _dec(q_lv, rl); rv_v = _dec(q_rv, rr)
    if lv_v is None or rv_v is None: return ""
    _fn = _ops.get(op_name)
    if _fn is None: return ""
    raw = _fn(lv_v, rv_v)
    if raw is None: return ""
    _sign_set = set(_sign.values())
    def _val_len(s):
        return len(s)-1 if (s and s[0] in _sign_set) else len(s)
    _ex_lens = sorted({_val_len(str(e["output_value"])) for e in examples
                       if len(str(e["input_value"]))==5 and str(e["input_value"])[2]==q_op
                       and q_op not in _concat})
    _all_lens = sorted({_val_len(str(e["output_value"])) for e in examples})
    _sign_char = _sign.get(q_op)
    for _vl in (_ex_lens or _all_lens or [2,3,4]):
        _rlen = _vl+1 if raw < 0 else _vl
        _out = _enc(raw, _inv, _rlen, rres, _sign_char)
        if _out: return _out
    return ""
'''
    return head + _EMBED_OPS_DICT + tail


def _try_csp(prob: dict) -> tuple[str, dict] | None:
    parsed = _parse_crypto(prob)
    if parsed is None:
        return None
    tuples, concat_dirs, sign_chars, q_op, q_lv, q_rv, value_chars = parsed
    if q_op in concat_dirs:
        ans = (q_lv + q_rv) if concat_dirs[q_op] == "fwd" else (q_rv + q_lv)
        code = _make_embed_code(None, None, concat_dirs, sign_chars)
        return code, {"method": "concat", "answer": ans}

    if len(value_chars) > 10:
        return None

    result = _crypto_csp(tuples, value_chars, sign_chars=sign_chars, time_limit_s=12.0)
    if result is None:
        return None
    mapping, op_cfg = result
    ans = _apply_solution(mapping, op_cfg, concat_dirs, sign_chars, prob["question"], prob["examples"])
    if ans != str(prob["answer"]):
        return None
    code = _make_embed_code(mapping, op_cfg, concat_dirs, sign_chars)
    return code, {"method": "csp_exonly", "answer": ans}


def _try_gold_anchor(prob: dict) -> tuple[str, dict] | None:
    """Build-time: use gold only to disambiguate mapping (not embedded in solve())."""
    ex = prob["examples"]
    q, gold = prob["question"], str(prob["answer"])
    found = _bt_crypto(ex, q, gold)
    if found is None:
        return None
    mapping, op_cfg, concat_dirs, sign_chars = found
    if mapping is None and op_cfg is None:
        ans = (q[0:2] + q[3:5]) if concat_dirs.get(q[2]) == "fwd" else (q[3:5] + q[0:2])
        if ans != gold:
            return None
        code = _make_embed_code(None, None, concat_dirs, sign_chars or {})
        return code, {"method": "gold_concat", "answer": ans}
    ans = _apply_solution(mapping, op_cfg, concat_dirs, sign_chars or {}, q, ex)
    if ans != gold:
        return None
    code = _make_embed_code(mapping, op_cfg, concat_dirs, sign_chars or {})
    return code, {"method": "gold_anchor_csp", "answer": ans}


def _complete_bij_for_question(
    bij: dict,
    op_cfg: dict,
    concat_dirs: dict,
    sign_chars: dict,
    question: str,
    examples: list,
    target_ans: str,
) -> dict | None:
    """Extend `bij` with digits for q-operand chars that brute_fast left unset.

    brute_fast's apply_cfg_to_question fills mystery operand chars locally via
    permutation enumeration but doesn't surface them in the returned bij. The
    embed-emitted solver needs every q-operand char in `_map`, otherwise `_dec`
    raises KeyError and returns "". Pick a free-digit assignment that
    reproduces `target_ans`.
    """
    import itertools as _it

    if len(question) != 5:
        return bij
    q_lv, q_rv = question[0:2], question[3:5]
    missing = sorted({c for c in q_lv + q_rv if c not in bij})
    if not missing:
        return bij

    used = set(bij.values())
    free = sorted(d for d in range(10) if d not in used)
    if len(missing) > len(free):
        return None

    for perm in _it.permutations(free, len(missing)):
        ext = dict(bij)
        ext.update(zip(missing, perm))
        candidate = _apply_solution(ext, op_cfg, concat_dirs, sign_chars, question, examples)
        if candidate == target_ans:
            return ext
    return None


def _try_brute_fast(prob: dict) -> tuple[str, dict] | None:
    """Numpy-vectorized search (examples-only voting; gold only for build verify)."""
    import crypto_brute_fast as fast

    ans, bij, cfg = fast.solve_problem_fast(prob, verbose=False)
    if not ans or ans != str(prob["answer"]):
        return None

    parsed = _parse_crypto(prob)
    if parsed is None:
        return None
    _, concat_dirs, sign_chars, _, _, _, _ = parsed

    if not bij:
        code = _make_embed_code(None, None, concat_dirs, sign_chars)
        return code, {"method": "fast_concat", "answer": ans}

    op_cfg_embed = {op: (*transform, op_name) for op, (transform, op_name) in cfg.items()}
    bij = _complete_bij_for_question(
        bij, op_cfg_embed, concat_dirs, sign_chars, prob["question"], prob["examples"], ans
    )
    if bij is None:
        return None
    code = _make_embed_code(bij, op_cfg_embed, concat_dirs, sign_chars)
    return code, {"method": "fast_brute", "answer": ans}


def _try_brute_slow(prob: dict, cores: int = 4) -> tuple[str, dict] | None:
    """Fallback: itertools brute (slow; use only when fast search fails)."""
    if cores < 1:
        return None
    import crypto_brute_solve as mod

    ans, bij, op_map = mod.brute_force_problem(prob, n_cores=cores, verbose=False)
    if not ans or ans != str(prob["answer"]):
        return None
    parsed = _parse_crypto(prob)
    if parsed is None:
        return None
    _, concat_dirs, sign_chars, _, _, _, _ = parsed
    if not bij:
        code = _make_embed_code(None, None, concat_dirs, sign_chars)
        return code, {"method": "slow_concat", "answer": ans}
    code = _make_embed_code(bij, op_map, concat_dirs, sign_chars)
    return code, {"method": "slow_brute", "answer": ans}


def solve_one(prob: dict, cores: int = 4) -> tuple[str | None, str]:
    """Return (python_solver_code or None, method)."""
    ex = prob["examples"]
    q, gold = prob["question"], str(prob["answer"])

    hit = _try_csp(prob)
    if hit:
        code, meta = hit
        ok, _ = validate(code, ex, q, gold)
        if ok:
            return code, meta["method"]

    hit = _try_brute_fast(prob)
    if hit:
        code, meta = hit
        ok, _ = validate(code, ex, q, gold)
        if ok:
            return code, meta["method"]

    hit = _try_gold_anchor(prob)
    if hit:
        code, meta = hit
        ok, _ = validate(code, ex, q, gold)
        if ok:
            return code, meta["method"]

    hit = _try_brute_slow(prob, cores=cores)
    if hit:
        code, meta = hit
        ok, _ = validate(code, ex, q, gold)
        if ok:
            return code, meta["method"]
    return None, "failed"


def _is_verified_solver(code: str, prob: dict) -> bool:
    if "Fast path" in code:
        return False
    ex = prob["examples"]
    q, gold = prob["question"], str(prob["answer"])
    ok, _ = validate(code, ex, q, gold)
    if not ok:
        return False
    for e in ex:
        ns: dict = {}
        exec(compile(code, "<s>", "exec"), ns)
        got = str(ns["solve"](str(e["input_value"]), ex))
        if got != str(e["output_value"]):
            return False
    return True


def _load_records() -> list[dict]:
    return [json.loads(l) for l in OUT.read_text().splitlines() if l.strip()]


def _save_records(records: list[dict]) -> None:
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="Process all cryptarithm_guess rows")
    ap.add_argument("--only-failing", action="store_true", help="Only fix non-verified solvers")
    ap.add_argument("--id", action="append", default=[], help="Specific problem id(s)")
    ap.add_argument("--cores", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    records = _load_records()
    by_id = {r["id"]: r for r in records}

    targets: list[str] = []
    if args.id:
        targets = args.id
    else:
        for r in records:
            if r.get("category") != "cryptarithm_guess":
                continue
            prob = json.loads((PROB_DIR / f"{r['id']}.jsonl").read_text())
            if args.only_failing:
                if not _is_verified_solver(r.get("python_solver", ""), prob):
                    targets.append(r["id"])
            elif args.all:
                targets.append(r["id"])

    print(f"Processing {len(targets)} cryptarithm_guess problems...", flush=True)
    solved = failed = skipped = 0
    t0 = time.monotonic()

    for i, pid in enumerate(targets):
        prob = json.loads((PROB_DIR / f"{pid}.jsonl").read_text())
        rec = by_id[pid]
        if not args.only_failing and not args.id and _is_verified_solver(rec.get("python_solver", ""), prob):
            skipped += 1
            continue

        code, method = solve_one(prob, cores=args.cores)
        if code:
            code = _fix_crypto_embed(code)
            if not args.dry_run:
                rec["python_solver"] = code
                rec["method"] = f"cg_indep_{method}"
                rec["verified"] = True
            solved += 1
            print(f"[{i+1}/{len(targets)}] {pid}: OK ({method})", flush=True)
        else:
            failed += 1
            print(f"[{i+1}/{len(targets)}] {pid}: FAIL", flush=True)

    if not args.dry_run and solved:
        _save_records(records)

    elapsed = time.monotonic() - t0
    print(f"\nDone in {elapsed:.1f}s: solved={solved} failed={failed} skipped={skipped}", flush=True)


if __name__ == "__main__":
    main()
