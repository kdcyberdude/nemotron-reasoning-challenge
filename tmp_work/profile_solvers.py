#!/usr/bin/env python3
"""Profile verified cryptarithm_deduce solvers — extract (op, transform, sign) signatures.

Reads solver_dataset.jsonl, extracts _op_cfg, _sign, _concat dicts from each embedded
solver via regex/AST. Prints frequency distribution to spot common patterns and any gaps.
"""
from __future__ import annotations
import ast
import json
import re
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SOLVERS = REPO / "dataset" / "solver_dataset.jsonl"


def _extract_dict_literal(code: str, varname: str) -> dict | None:
    """Find `_varname = {...}` line and parse the dict via ast."""
    pat = re.compile(rf"^\s*{re.escape(varname)}\s*=\s*(\{{.*?\}})", re.MULTILINE | re.DOTALL)
    m = pat.search(code)
    if not m:
        return None
    try:
        return ast.literal_eval(m.group(1))
    except Exception:
        return None


def main() -> int:
    rows = [json.loads(l) for l in SOLVERS.read_text().splitlines() if l.strip()]
    verified = [r for r in rows if r.get("category") == "cryptarithm_deduce" and r.get("verified")]
    print(f"verified cryptarithm_deduce solvers: {len(verified)}")

    method_count = Counter(r.get("method", "?") for r in verified)
    print(f"by method: {method_count.most_common()}")

    op_counts: Counter = Counter()
    transform_counts: Counter = Counter()
    sign_used = Counter()
    concat_used = Counter()
    has_op_cfg = 0
    has_sign = 0
    has_concat = 0
    no_dicts = 0
    for r in verified:
        code = r.get("python_solver", "")
        op_cfg = _extract_dict_literal(code, "_op_cfg")
        sign = _extract_dict_literal(code, "_sign")
        concat = _extract_dict_literal(code, "_concat")
        any_d = False
        if op_cfg:
            has_op_cfg += 1
            any_d = True
            for op, cfg in op_cfg.items():
                if isinstance(cfg, tuple) and len(cfg) == 4:
                    rl, rr, rres, name = cfg
                    op_counts[name] += 1
                    transform_counts[(rl, rr, rres)] += 1
                elif isinstance(cfg, list) and len(cfg) == 4:
                    rl, rr, rres, name = cfg
                    op_counts[name] += 1
                    transform_counts[(rl, rr, rres)] += 1
        if sign:
            has_sign += 1
            any_d = True
            sign_used["any"] += 1
        if concat:
            has_concat += 1
            any_d = True
            concat_used["any"] += 1
        if not any_d:
            no_dicts += 1

    print(f"\nsolvers with _op_cfg: {has_op_cfg}")
    print(f"solvers with _sign:   {has_sign}")
    print(f"solvers with _concat: {has_concat}")
    print(f"solvers without recognizable dicts: {no_dicts}")

    print(f"\nop_name frequency ({sum(op_counts.values())} total op assignments):")
    for n, c in op_counts.most_common():
        print(f"  {n}: {c}")

    print(f"\ntransform (rev_lv, rev_rv, rev_result) frequency:")
    for t, c in transform_counts.most_common():
        print(f"  {t}: {c}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
