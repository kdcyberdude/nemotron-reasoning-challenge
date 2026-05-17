"""
Parallel CSP solver for cryptarithm_deduce and cryptarithm_guess problems.

Format (per huikang-upstream/reasoners/cryptarithm.py + investigators/cryptarithm_deduce.py):
    Input  : s0 s1 op s3 s4    (two 2-digit numbers joined by an operator)
    Output : the result encoded back in the cipher
    Each cipher symbol maps to a unique digit 0-9 (fallback: non-unique).
    Operators: add, abs_diff, mul, concat (a*100+b), rev_concat (b*100+a).

Strategy:
    1. If query operator only ever yields concat / rev_concat in examples,
       directly emit the concat/rev_concat answer.
    2. Otherwise CSP backtrack over digit assignments + per-operator choices,
       constrained by every non-concat example. Collect all answer candidates
       for the question; emit the most common (with consensus check for guess).

Parallelization: multiprocessing.Pool across all CPUs, one problem per task.
Each worker runs with an alarm-based timeout so a pathological problem can't
stall the pool.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path


# -------- operator semantics ----------------------------------------------
OPS = [
    lambda a, b: a + b,          # 0 add
    lambda a, b: abs(a - b),     # 1 abs_diff
    lambda a, b: a * b,          # 2 mul
    lambda a, b: a * 100 + b,    # 3 concat
    lambda a, b: b * 100 + a,    # 4 rev_concat
]
OP_NAMES = ["add", "abs_diff", "mul", "concat", "rev_concat"]


def num_to_digits(n: int) -> tuple[int, ...]:
    if n == 0:
        return (0,)
    out: list[int] = []
    while n > 0:
        out.append(n % 10)
        n //= 10
    return tuple(reversed(out))


def is_concat_example(ex):
    s0, s1, _op, s3, s4, rsyms = ex
    return rsyms == (s0, s1, s3, s4) or rsyms == (s3, s4, s0, s1)


# -------- CSP solver -------------------------------------------------------
class Solver:
    """Backtracking solver that enumerates digit + operator assignments
    consistent with every (arithmetic, non-concat) example, then for each
    consistent assignment computes the question's predicted output. The
    predicted output is the most common candidate across all consistent
    assignments."""

    def __init__(self, examples, query, unique: bool = True, max_solutions: int = 500):
        self.examples = examples
        self.query = query
        self.unique = unique
        self.mapping: dict[str, int] = {}
        self.used: set[int] = set()
        self.op_assign: dict[str, int] = {}
        self.answers: Counter[str] = Counter()
        self.answer_info: dict[str, tuple[dict[str, int], dict[str, str]]] = {}
        self.max_solutions = max_solutions

    def solve(self):
        self._process(0)
        if not self.answers:
            return None, ({}, {}), 0
        best, best_count = self.answers.most_common(1)[0]
        total = sum(self.answers.values())
        # For non-unique fallback, require some consensus on the question output
        if not self.unique and total > 1 and best_count < total * 0.3:
            return None, ({}, {}), total
        return best, self.answer_info.get(best, ({}, {})), total

    # -- backtracking core -------------------------------------------------
    def _process(self, idx):
        if len(self.answers) >= self.max_solutions:
            return
        if idx == len(self.examples):
            self._compute_query()
            return

        s0, s1, op_sym, s3, s4, rsyms = self.examples[idx]
        rlen = len(rsyms)

        # Output length constrains which operators are feasible for this example
        feasible_ops: list[int] = []
        if rlen <= 3:
            feasible_ops.append(0)  # add: 0..198
        if rlen <= 2:
            feasible_ops.append(1)  # abs_diff: 0..99
        if rlen <= 4:
            feasible_ops.append(2)  # mul: 0..9801
        if rlen == 4:
            feasible_ops.append(3)  # concat
            feasible_ops.append(4)  # rev_concat

        for d0 in self._vals(s0):
            n0 = self._assign(s0, d0)
            if n0 is None:
                continue
            for d1 in self._vals(s1):
                n1 = self._assign(s1, d1)
                if n1 is None:
                    continue
                lv = d0 * 10 + d1
                for d3 in self._vals(s3):
                    n3 = self._assign(s3, d3)
                    if n3 is None:
                        continue
                    for d4 in self._vals(s4):
                        n4 = self._assign(s4, d4)
                        if n4 is None:
                            continue
                        rv = d3 * 10 + d4

                        ops_to_try = (
                            [self.op_assign[op_sym]]
                            if op_sym in self.op_assign
                            else feasible_ops
                        )

                        for op_id in ops_to_try:
                            result_val = OPS[op_id](lv, rv)
                            if op_id >= 3:
                                # concat / rev_concat always 4 digits
                                if result_val < 0 or result_val >= 10000:
                                    continue
                                rd = (
                                    result_val // 1000,
                                    (result_val // 100) % 10,
                                    (result_val // 10) % 10,
                                    result_val % 10,
                                )
                            else:
                                rd = num_to_digits(result_val)
                            if len(rd) != rlen:
                                continue

                            assigns = []
                            ok = True
                            for rs, rdig in zip(rsyms, rd):
                                ns = self._assign(rs, rdig)
                                if ns is None:
                                    ok = False
                                    break
                                assigns.append((rs, ns))

                            if ok:
                                op_new = op_sym not in self.op_assign
                                if op_new:
                                    self.op_assign[op_sym] = op_id
                                self._process(idx + 1)
                                if op_new:
                                    del self.op_assign[op_sym]

                            for rs, ns in reversed(assigns):
                                self._undo(rs, ns)

                            if len(self.answers) >= self.max_solutions:
                                self._undo(s4, n4)
                                self._undo(s3, n3)
                                self._undo(s1, n1)
                                self._undo(s0, n0)
                                return

                        self._undo(s4, n4)
                    self._undo(s3, n3)
                self._undo(s1, n1)
            self._undo(s0, n0)

    def _vals(self, sym):
        if sym in self.mapping:
            return (self.mapping[sym],)
        if self.unique:
            return tuple(d for d in range(10) if d not in self.used)
        return range(10)

    def _assign(self, sym, dig):
        if sym in self.mapping:
            return False if self.mapping[sym] == dig else None
        if self.unique and dig in self.used:
            return None
        self.mapping[sym] = dig
        if self.unique:
            self.used.add(dig)
        return True

    def _undo(self, sym, was_new):
        if was_new is True:
            if self.unique:
                self.used.discard(self.mapping[sym])
            del self.mapping[sym]

    def _compute_query(self):
        qs0, qs1, qop, qs3, qs4 = self.query
        for s in (qs0, qs1, qs3, qs4):
            if s not in self.mapping:
                return

        ql = self.mapping[qs0] * 10 + self.mapping[qs1]
        qr = self.mapping[qs3] * 10 + self.mapping[qs4]
        op_candidates = (
            [self.op_assign[qop]] if qop in self.op_assign else range(len(OP_NAMES))
        )

        d2s: dict[int, str] = {}
        for s, d in self.mapping.items():
            d2s.setdefault(d, s)

        for op_id in op_candidates:
            result_val = OPS[op_id](ql, qr)
            if op_id >= 3:
                if result_val < 0 or result_val >= 10000:
                    continue
                rd = (
                    result_val // 1000,
                    (result_val // 100) % 10,
                    (result_val // 10) % 10,
                    result_val % 10,
                )
            else:
                rd = num_to_digits(result_val)

            parts = []
            ok = True
            for d in rd:
                if d not in d2s:
                    ok = False
                    break
                parts.append(d2s[d])
            if not ok:
                continue

            ans = "".join(parts)
            self.answers[ans] += 1
            if ans not in self.answer_info:
                op_info = {k: OP_NAMES[v] for k, v in self.op_assign.items()}
                op_info[qop] = OP_NAMES[op_id]
                self.answer_info[ans] = (dict(self.mapping), op_info)


# -------- per-problem driver ----------------------------------------------
def solve_problem(data: dict) -> dict:
    """Return a result dict with prediction, mapping, op_map, status."""
    examples = []
    for e in data["examples"]:
        inp = e["input_value"]
        out = e["output_value"]
        examples.append((inp[0], inp[1], inp[2], inp[3], inp[4], tuple(out)))
    q = data["question"]
    query = (q[0], q[1], q[2], q[3], q[4])

    concat_ops: set[str] = set()
    nonconcat_ops: set[str] = set()
    for ex in examples:
        if is_concat_example(ex):
            concat_ops.add(ex[2])
        else:
            nonconcat_ops.add(ex[2])

    q_op = query[2]

    # Pure-concat query op: trivial
    if q_op in concat_ops and q_op not in nonconcat_ops:
        for ex in examples:
            if ex[2] == q_op and is_concat_example(ex):
                s0, s1, _, s3, s4, rsyms = ex
                if rsyms == (s0, s1, s3, s4):
                    return {
                        "prediction": query[0] + query[1] + query[3] + query[4],
                        "op_map": {q_op: "concat"},
                        "mapping": {},
                        "n_consistent": 1,
                        "strategy": "concat-shortcut",
                    }
                return {
                    "prediction": query[3] + query[4] + query[0] + query[1],
                    "op_map": {q_op: "rev_concat"},
                    "mapping": {},
                    "n_consistent": 1,
                    "strategy": "rev_concat-shortcut",
                }

    arith_examples = [ex for ex in examples if not is_concat_example(ex)]

    # Try unique digit mapping first
    s = Solver(arith_examples, query, unique=True)
    ans, (mapping, op_map), n = s.solve()
    if ans is not None:
        return {
            "prediction": ans,
            "mapping": mapping,
            "op_map": op_map,
            "n_consistent": n,
            "strategy": "csp-unique",
        }

    # Fallback: non-unique
    s2 = Solver(arith_examples, query, unique=False)
    ans, (mapping, op_map), n = s2.solve()
    if ans is not None:
        return {
            "prediction": ans,
            "mapping": mapping,
            "op_map": op_map,
            "n_consistent": n,
            "strategy": "csp-nonunique",
        }
    return {
        "prediction": None,
        "mapping": {},
        "op_map": {},
        "n_consistent": 0,
        "strategy": "no-solution",
    }


def _alarm_handler(signum, frame):
    raise TimeoutError("solver timeout")


def solve_one(problem: dict, timeout_seconds: int = 30) -> dict:
    """Worker entry point — sets a per-problem timeout."""
    signal.signal(signal.SIGALRM, _alarm_handler)
    t0 = time.time()
    try:
        signal.alarm(timeout_seconds)
        result = solve_problem(problem)
        signal.alarm(0)
        result["elapsed"] = time.time() - t0
        result["timed_out"] = False
    except TimeoutError:
        signal.alarm(0)
        result = {
            "prediction": None,
            "mapping": {},
            "op_map": {},
            "n_consistent": 0,
            "strategy": "timeout",
            "elapsed": time.time() - t0,
            "timed_out": True,
        }
    result["id"] = problem["id"]
    result["category"] = problem["category"]
    result["gold"] = problem.get("answer")
    result["model_correct"] = problem.get("model_correct")
    result["model_prediction"] = problem.get("model_prediction")
    result["verified"] = (
        result["prediction"] is not None
        and result["prediction"] == result["gold"]
    )
    return result


# -------- runner -----------------------------------------------------------
def load_problems(input_path: Path) -> list[dict]:
    return [json.loads(line) for line in open(input_path)]


def run(input_path: Path, output_path: Path, n_workers: int, timeout: int):
    problems = load_problems(input_path)
    print(f"Loaded {len(problems)} problems from {input_path}", flush=True)
    print(f"Running with {n_workers} workers, timeout={timeout}s per problem", flush=True)

    t0 = time.time()
    results: list[dict] = []

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futures = {pool.submit(solve_one, p, timeout): p["id"] for p in problems}
        done = 0
        for fut in as_completed(futures):
            res = fut.result()
            results.append(res)
            done += 1
            if done % 50 == 0 or done == len(problems):
                elapsed = time.time() - t0
                print(
                    f"[{done}/{len(problems)}] elapsed={elapsed:6.1f}s "
                    f"({done/elapsed:5.1f}/s)",
                    flush=True,
                )

    # Sort for deterministic output
    results.sort(key=lambda r: r["id"])
    with open(output_path, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    # Summary
    by_cat: dict[str, Counter] = {}
    for r in results:
        c = r["category"]
        bc = by_cat.setdefault(c, Counter())
        bc["total"] += 1
        if r["verified"]:
            bc["verified"] += 1
        elif r["prediction"] is None:
            bc["unsolved"] += 1
        else:
            bc["wrong"] += 1
        if r.get("timed_out"):
            bc["timed_out"] += 1

    print(f"\n=== Summary (output → {output_path}) ===")
    print(f"{'Category':<22} {'Total':>6} {'Verified':>10} {'Wrong':>8} {'Unsolved':>10} {'Timed-out':>10}")
    for cat, c in sorted(by_cat.items()):
        print(
            f"{cat:<22} {c['total']:>6} {c['verified']:>10} "
            f"{c['wrong']:>8} {c['unsolved']:>10} {c['timed_out']:>10}  "
            f"({c['verified']/c['total']*100:.1f}%)"
        )
    print(f"Total elapsed: {time.time()-t0:.1f}s")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--input",
        default="/home/kd/Desktop/proj/kaggle/nemotron_data/crypto_solver/all_cryptarithm.jsonl",
    )
    p.add_argument(
        "--output",
        default="/home/kd/Desktop/proj/kaggle/nemotron_data/crypto_solver/solver_predictions.jsonl",
    )
    p.add_argument("--workers", type=int, default=os.cpu_count() or 8)
    p.add_argument("--timeout", type=int, default=30)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(Path(args.input), Path(args.output), args.workers, args.timeout)
