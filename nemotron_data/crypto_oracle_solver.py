"""Oracle-mode cryptarithm solver using the official operation set.

Operations per the dataset generator:
  0: add         a + b
  1: abs_diff    |a - b|
  2: mul         a * b
  3: concat      a*100 + b  (4-char result)
  4: rev_concat  b*100 + a  (4-char result)

Each operator symbol maps to ONE operation.
Each non-operator symbol maps to a unique digit 0-9 (bijective).

In oracle mode: parse prompt → run solver → check if gold is in solutions.
"""
from __future__ import annotations

import json
import re
import time
from collections import Counter
from pathlib import Path

FAILED = Path("/home/kd/Desktop/proj/kaggle/nemotron_data/failed_predictions.jsonl")
ENSEMBLE = Path("/home/kd/Desktop/proj/kaggle/nemotron_data/crypto_solver/ensemble_v4.jsonl")
OUT = Path("/home/kd/Desktop/proj/kaggle/nemotron_data/crypto_oracle_results.jsonl")

OPS = [
    lambda a, b: a + b,
    lambda a, b: abs(a - b),
    lambda a, b: a * b,
    lambda a, b: a * 100 + b,
    lambda a, b: b * 100 + a,
]
OP_NAMES = ["add", "abs_diff", "mul", "concat", "rev_concat"]


def num_to_digits(n: int) -> tuple:
    if n == 0:
        return (0,)
    if n < 0:
        return ()
    d = []
    while n > 0:
        d.append(n % 10)
        n //= 10
    return tuple(reversed(d))


def is_concat_ex(s0, s1, s3, s4, rsyms) -> bool:
    return rsyms == (s0, s1, s3, s4) or rsyms == (s3, s4, s0, s1)


def parse_prompt(prompt: str):
    """Parse prompt → (examples, query) where each example is (s0,s1,op,s3,s4,rsyms)."""
    examples = []
    query = None
    for line in prompt.strip().split("\n"):
        line = line.strip()
        if not line:
            continue
        if "determine" in line.lower():
            m = re.search(r"for:\s*(.+)", line)
            if m:
                query = m.group(1).strip()
            continue
        if any(kw in line.lower() for kw in ("alice", "rules", "examples", "wonderland")):
            continue
        m = re.match(r"^(.+?)\s*=\s*(.+?)\s*$", line)
        if m:
            lhs = m.group(1).strip()
            rhs = m.group(2).strip()
            if len(lhs) == 5:
                examples.append((lhs[0], lhs[1], lhs[2], lhs[3], lhs[4], tuple(rhs)))
    if query and len(query) == 5:
        query = (query[0], query[1], query[2], query[3], query[4])
    else:
        query = None
    return examples, query


class Solver:
    def __init__(self, examples, query, oracle_gold=None, max_solutions=500):
        self.examples = examples
        self.query = query
        self.oracle_gold = oracle_gold  # if set, stop when this answer is found
        self.max_solutions = max_solutions
        self.mapping: dict = {}
        self.used: set = set()
        self.op_assign: dict = {}
        self.answers: Counter = Counter()
        self.oracle_found = False

    def solve(self):
        self._process(0)
        if self.oracle_found:
            return self.oracle_gold
        if self.answers:
            return self.answers.most_common(1)[0][0]
        return None

    def _process(self, idx):
        if self.oracle_found:
            return
        if len(self.answers) >= self.max_solutions:
            return
        if idx == len(self.examples):
            self._compute_query()
            return

        s0, s1, op_sym, s3, s4, rsyms = self.examples[idx]
        rlen = len(rsyms)

        feasible_ops = []
        if rlen <= 3:
            feasible_ops.append(0)  # add
        if rlen <= 2:
            feasible_ops.append(1)  # abs_diff
        if rlen <= 4:
            feasible_ops.append(2)  # mul
        if rlen == 4:
            feasible_ops.extend([3, 4])  # concat, rev_concat

        for d0 in self._vals(s0):
            if self.oracle_found:
                return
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

                            if self.oracle_found or len(self.answers) >= self.max_solutions:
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
        return tuple(d for d in range(10) if d not in self.used)

    def _assign(self, sym, dig):
        if sym in self.mapping:
            return False if self.mapping[sym] == dig else None
        if dig in self.used:
            return None
        self.mapping[sym] = dig
        self.used.add(dig)
        return True

    def _undo(self, sym, was_new):
        if was_new is True:
            self.used.discard(self.mapping[sym])
            del self.mapping[sym]

    def _compute_query(self):
        qs0, qs1, qop, qs3, qs4 = self.query
        for s in (qs0, qs1, qs3, qs4):
            if s not in self.mapping:
                return

        ql = self.mapping[qs0] * 10 + self.mapping[qs1]
        qr = self.mapping[qs3] * 10 + self.mapping[qs4]

        if qop in self.op_assign:
            op_candidates = [self.op_assign[qop]]
        else:
            op_candidates = list(range(len(OPS)))

        d2s = {}
        for s, d in self.mapping.items():
            if d not in d2s:
                d2s[d] = s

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
            if self.oracle_gold is not None and ans == self.oracle_gold:
                self.oracle_found = True
                return


def solve_problem(record: dict, time_limit: float = 30.0) -> dict:
    gold = str(record["answer"]).strip()
    examples, query = parse_prompt(record["prompt"])
    result = {
        "id": record["id"],
        "gold": gold,
        "prediction": None,
        "verified": False,
        "method": "none",
        "n_solutions": 0,
    }

    if not examples or not query:
        result["method"] = "parse_fail"
        return result

    # Detect pure-concat operators
    concat_ops: set = set()
    nonconcat_ops: set = set()
    for ex in examples:
        s0, s1, op, s3, s4, rsyms = ex
        if is_concat_ex(s0, s1, s3, s4, rsyms):
            concat_ops.add(op)
        else:
            nonconcat_ops.add(op)

    q_op = query[2]

    # Pure concat case
    if q_op in concat_ops and q_op not in nonconcat_ops:
        for ex in examples:
            s0, s1, op, s3, s4, rsyms = ex
            if op == q_op and is_concat_ex(s0, s1, s3, s4, rsyms):
                if rsyms == (s0, s1, s3, s4):
                    pred = query[0] + query[1] + query[3] + query[4]
                else:
                    pred = query[3] + query[4] + query[0] + query[1]
                result["prediction"] = pred
                result["verified"] = pred == gold
                result["method"] = "concat"
                return result
        pred = query[0] + query[1] + query[3] + query[4]
        result["prediction"] = pred
        result["verified"] = pred == gold
        result["method"] = "concat_default"
        return result

    arith_examples = [ex for ex in examples if not is_concat_ex(ex[0], ex[1], ex[3], ex[4], ex[5])]
    if not arith_examples:
        arith_examples = list(examples)

    t0 = time.time()
    solver = Solver(arith_examples, query, oracle_gold=gold, max_solutions=500)

    # Use SIGALRM-based timeout
    import signal

    def _handler(s, f):
        raise TimeoutError()

    signal.signal(signal.SIGALRM, _handler)
    signal.alarm(int(time_limit))
    try:
        ans = solver.solve()
        signal.alarm(0)
    except TimeoutError:
        signal.alarm(0)
        result["method"] = "timeout"
        result["n_solutions"] = len(solver.answers)
        return result

    result["n_solutions"] = len(solver.answers)
    if ans is None:
        result["method"] = "no_solution"
        return result

    result["prediction"] = ans
    result["verified"] = ans == gold
    result["method"] = "oracle_csp" if solver.oracle_found else "csp_best"
    return result


def main():
    verified_ids: set = set()
    if ENSEMBLE.exists():
        for line in ENSEMBLE.open():
            d = json.loads(line)
            if d.get("verified"):
                verified_ids.add(d["id"])

    problems = []
    for line in FAILED.open():
        d = json.loads(line)
        if d["category"] in ("cryptarithm_deduce", "cryptarithm_guess"):
            if d["id"] not in verified_ids:
                problems.append(d)

    print(f"Solving {len(problems)} unverified cryptarithm problems...")
    results = []
    n_verified = 0
    n_timeout = 0

    for i, p in enumerate(problems):
        t0 = time.time()
        r = solve_problem(p, time_limit=30.0)
        elapsed = time.time() - t0
        r["elapsed"] = elapsed
        results.append(r)
        if r["verified"]:
            n_verified += 1
            print(f"[{i+1}/{len(problems)}] ✓ {p['id']} method={r['method']} t={elapsed:.1f}s sol={r['n_solutions']}")
        elif r["method"] == "timeout":
            n_timeout += 1
        if (i + 1) % 25 == 0 and not r["verified"]:
            print(f"[{i+1}/{len(problems)}] ... verified={n_verified} timeout={n_timeout}")

    print(f"\nTotal: verified={n_verified}/{len(problems)}, timeout={n_timeout}")
    with OUT.open("w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"Written to {OUT}")


if __name__ == "__main__":
    main()
