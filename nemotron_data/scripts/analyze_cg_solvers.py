#!/usr/bin/env python3
"""Cluster per-problem cryptarithm_guess solvers to guide generic synthesis."""
from __future__ import annotations

import ast
import json
import re
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
OUT = REPO / "dataset" / "solver_dataset.jsonl"
INDEP = REPO / "cryptarithm_guess_plan" / "data" / "indep_solvers"


def _features(code: str) -> dict:
    feats = {
        "has_fast_path": "input_value" in code and "Fast path" in code,
        "has_embed_map": "_map = {" in code,
        "has_tt_rev": "rev_a" in code or "[::-1]" in code,
        "has_neg_abs": "neg_abs" in code or "-abs(" in code,
        "has_concat": "_concat" in code,
        "uses_re": "import re" in code or "re.match" in code,
        "method": None,
    }
    for op in ("add", "sub", "mul", "abs_diff", "xor", "concat"):
        if op in code:
            feats[f"op_{op}"] = True
    return feats


def main():
    records = [json.loads(l) for l in OUT.read_text().splitlines() if l.strip()]
    cg = [r for r in records if r.get("category") == "cryptarithm_guess"]

    methods = Counter(r.get("method", "?") for r in cg)
    print("methods:", dict(methods))

    verified = sum(1 for r in cg if r.get("verified"))
    print(f"verified flag: {verified}/{len(cg)}")

    hack = sum(1 for r in cg if "Fast path" in r.get("python_solver", ""))
    print(f"fast-path hacks: {hack}")

    indep = list(INDEP.glob("*.py")) if INDEP.exists() else []
    print(f"indep_solvers on disk: {len(indep)}")

    if indep:
        print("indep ids:", ", ".join(p.stem for p in indep[:20]))


if __name__ == "__main__":
    main()
