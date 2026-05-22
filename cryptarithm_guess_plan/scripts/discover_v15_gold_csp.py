#!/usr/bin/env python3
"""Build-time: CSP with question+gold anchor, emit v15 embed solver."""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from itertools import product
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CRYPTO = REPO / "nemotron_data" / "crypto_solver"
sys.path.insert(0, str(CRYPTO))
sys.path.insert(0, str(REPO))

from solver_v15 import RULES, find_per_op_solutions, csp_check_fixed  # noqa: E402
from cryptarithm_guess_plan.scripts.build_indep_v15 import (  # noqa: E402
    _make_solver_code,
    _to_examples,
)
from nemotron_data.scripts.build_solver_dataset import validate  # noqa: E402

PROB_DIR = REPO / "dataset" / "problems"
OUT_DIR = REPO / "cryptarithm_guess_plan" / "data" / "indep_solvers"


def discover(prob: dict, budget: float = 600.0) -> tuple[str | None, str]:
    gold = str(prob["answer"])
    q = str(prob["question"])
    examples = _to_examples(prob)
    q_op = q[2]

    # Augment with query example (build-time only) so unseen op gets a constraint
    aug = list(examples)
    if not any(ex[2] == q_op for ex in examples):
        aug.append((q[0], q[1], q[2], q[3], q[4], tuple(gold)))

    by_op: dict[str, list] = defaultdict(list)
    for ex in aug:
        by_op[ex[2]].append((ex[0], ex[1], ex[3], ex[4], ex[5]))

    t0 = time.time()
    deadline = t0 + budget

    per_op = {}
    for op, exs in by_op.items():
        per_op[op] = find_per_op_solutions(
            {op: exs}, RULES, time.time() + min(120, deadline - time.time()), max_solutions=400
        )[op]
        if not per_op[op]:
            return None, f"no_per_op:{op}"
        seen: set[str] = set()
        uniq = []
        for n, f, _m in per_op[op]:
            if n not in seen:
                seen.add(n)
                uniq.append((n, f))
        per_op[op] = uniq

    op_list = sorted(by_op.keys())
    pools = [per_op[op] for op in op_list]

    for combo in product(*pools):
        if time.time() > deadline:
            break
        op_rules = {op_list[i]: (combo[i][0], combo[i][1]) for i in range(len(op_list))}
        m = csp_check_fixed(aug, op_rules, min(deadline, time.time() + 30))
        if m is None:
            continue
        # Runtime solver uses training examples only — mapping/rules must fit them
        from solver_v15 import joint_verify

        train_rules = {op: op_rules[op] for op in {ex[2] for ex in examples}}
        if not joint_verify(examples, m, train_rules):
            continue
        code = _make_solver_code(m, op_rules)
        ok, msg = validate(code, prob["examples"], q, gold)
        if ok:
            return code, "gold_aug_csp"
        return None, f"validate_fail:{msg}"

    return None, "no_joint"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", action="append", required=True)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for pid in args.id:
        prob = json.loads((PROB_DIR / f"{pid}.jsonl").read_text())
        code, msg = discover(prob)
        if code:
            (OUT_DIR / f"{pid}.py").write_text(code)
            print(f"OK {pid} ({msg})")
        else:
            print(f"FAIL {pid}: {msg}")


if __name__ == "__main__":
    main()
