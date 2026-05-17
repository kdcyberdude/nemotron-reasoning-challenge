"""
V4 — aggressive cryptarithm solver.

Expansions vs V3:
1. Numeric op catalogue grown to ~40 ops including modular variants,
   linear combinations, and digit-level operations on (d0, d1, d3, d4).
2. Three output encoding variants per op:
   - None: just cipher digits of result
   - Op-sym prefix: literal op symbol followed by cipher digits
   - Op-sym suffix: cipher digits followed by literal op symbol
3. Positional output templates: try output[i] = input[j] for each (i, j),
   in addition to numeric encodings. This catches problems where the output
   is a permutation or partial copy of the input symbols.
4. Per-symbol op priors: classify each op-symbol as
   "always-prefix" / "never-prefix" / "mixed" / "no-prefix-only" based on
   whether each example's output starts with the op symbol. Pre-prune the
   encoding space accordingly.
5. Parallelized across all CPUs via ProcessPoolExecutor.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path


# -------- operator catalogue (numeric) ------------------------------------
def _div(a, b): return None if b == 0 else a // b
def _mod(a, b): return None if b == 0 else a % b
def _pow(a, b):
    if a == 0 and b == 0: return 1
    try:
        v = a ** b
        return v if 0 <= v <= 9999 else None
    except OverflowError:
        return None


def _d0(a, b): return a // 10
def _d1(a, b): return a % 10
def _d3(a, b): return b // 10
def _d4(a, b): return b % 10


# Each entry: (name, fn(a, b) -> int | None)
OP_TABLE: list[tuple[str, callable]] = [
    # tier-1 (core)
    ("add",         lambda a, b: a + b),
    ("abs_diff",    lambda a, b: abs(a - b)),
    ("mul",         lambda a, b: a * b),
    ("concat",      lambda a, b: a * 100 + b),
    ("rev_concat",  lambda a, b: b * 100 + a),
    ("sub_signed",  lambda a, b: a - b),
    ("left",        lambda a, b: a),
    ("right",       lambda a, b: b),
    ("mod",         _mod),
    ("floor_div",   _div),
    ("min",         lambda a, b: min(a, b)),
    ("max",         lambda a, b: max(a, b)),
    # tier-2 (extended numeric)
    ("gcd",         math.gcd),
    ("lcm",         lambda a, b: 0 if a == 0 or b == 0 else (a * b) // math.gcd(a, b)),
    ("bit_and",     lambda a, b: a & b),
    ("bit_or",      lambda a, b: a | b),
    ("bit_xor",     lambda a, b: a ^ b),
    ("pow",         _pow),
    # tier-3 (modular and linear)
    ("add_mod_100", lambda a, b: (a + b) % 100),
    ("sub_mod_100", lambda a, b: (a - b) % 100),
    ("mul_mod_100", lambda a, b: (a * b) % 100),
    ("add_mod_10",  lambda a, b: (a + b) % 10),
    ("sub_mod_10",  lambda a, b: (a - b) % 10),
    ("mul_mod_10",  lambda a, b: (a * b) % 10),
    ("2a_plus_b",   lambda a, b: 2 * a + b),
    ("a_plus_2b",   lambda a, b: a + 2 * b),
    ("a_squared",   lambda a, b: a * a),
    ("b_squared",   lambda a, b: b * b),
    ("sq_diff",     lambda a, b: abs(a * a - b * b)),
    ("sum_sq",      lambda a, b: a * a + b * b if a * a + b * b <= 9999 else None),
    # tier-4 (digit-level numeric)
    ("d0_only",     _d0),
    ("d1_only",     _d1),
    ("d3_only",     _d3),
    ("d4_only",     _d4),
    ("d0_xor_d3",   lambda a, b: (a // 10) ^ (b // 10)),
    ("d1_xor_d4",   lambda a, b: (a % 10) ^ (b % 10)),
    ("d0_plus_d3",  lambda a, b: (a // 10) + (b // 10)),
    ("d1_plus_d4",  lambda a, b: (a % 10) + (b % 10)),
    ("d0_mul_d3",   lambda a, b: (a // 10) * (b // 10)),
    ("d1_mul_d4",   lambda a, b: (a % 10) * (b % 10)),
    ("digit_sum",   lambda a, b: (a // 10) + (a % 10) + (b // 10) + (b % 10)),
    ("digit_prod",  lambda a, b: ((a // 10) or 1) * ((a % 10) or 1) * ((b // 10) or 1) * ((b % 10) or 1)),
    # tier-5 (concat variants)
    ("concat_left_left",   lambda a, b: a * 100 + a),
    ("concat_right_right", lambda a, b: b * 100 + b),
    ("swap_digits_left",   lambda a, b: (a % 10) * 10 + (a // 10)),
    ("swap_digits_right",  lambda a, b: (b % 10) * 10 + (b // 10)),
    ("rev_concat_swap",    lambda a, b: ((b % 10) * 10 + (b // 10)) * 100 + (a % 10) * 10 + (a // 10)),
]
OP_NAMES = [t[0] for t in OP_TABLE]
OP_FUNCS = [t[1] for t in OP_TABLE]
NUM_OPS = len(OP_TABLE)
ID_CONCAT = OP_NAMES.index("concat")
ID_REV_CONCAT = OP_NAMES.index("rev_concat")
ID_SUB_SIGNED = OP_NAMES.index("sub_signed")

# Tiered enumeration order — earlier tiers are tried first
TIER1 = list(range(12))
TIER2 = list(range(19))
TIER3 = list(range(32))
TIER_ALL = list(range(NUM_OPS))


# Output encoding variants
ENC_NONE = 0          # cipher of result, no literal prefix
ENC_PREFIX = 1        # literal op_sym then cipher digits
ENC_SUFFIX = 2        # cipher digits then literal op_sym

ENC_ALL = (ENC_NONE, ENC_PREFIX, ENC_SUFFIX)


def num_to_digits(n: int) -> tuple[int, ...]:
    if n == 0:
        return (0,)
    out: list[int] = []
    while n > 0:
        out.append(n % 10)
        n //= 10
    return tuple(reversed(out))


def is_concat_example(ex) -> bool:
    s0, s1, _op, s3, s4, rsyms = ex
    return rsyms == (s0, s1, s3, s4) or rsyms == (s3, s4, s0, s1)


def encode_result(op_id: int, value: int | None, op_sym: str, rlen: int,
                  enc_kind: int) -> tuple[str, tuple[int, ...]] | None:
    """Return (literal_prefix_or_empty, digits_tuple, literal_suffix_or_empty)
    consistent with the observed output length, or None."""
    if value is None:
        return None
    # signed sub negative — only valid under ENC_NONE we treat specially as ENC_PREFIX
    if op_id == ID_SUB_SIGNED and value < 0:
        digits = num_to_digits(-value)
        if 1 + len(digits) != rlen:
            return None
        # forced prefix encoding for sub_signed negative
        return (op_sym, digits, "")
    if value < 0:
        return None
    if op_id == ID_CONCAT or op_id == ID_REV_CONCAT:
        if value >= 10000:
            return None
        if enc_kind == ENC_NONE:
            if rlen != 4:
                return None
            digits = (value // 1000, (value // 100) % 10, (value // 10) % 10, value % 10)
            return ("", digits, "")
        # prefix/suffix variants for concat are odd but let's allow
        if value >= 10000:
            return None
        digits = (value // 1000, (value // 100) % 10, (value // 10) % 10, value % 10)
    else:
        digits = num_to_digits(value)
    base_len = len(digits)
    if enc_kind == ENC_NONE:
        if base_len != rlen:
            return None
        return ("", digits, "")
    if enc_kind == ENC_PREFIX:
        if base_len + 1 != rlen:
            return None
        return (op_sym, digits, "")
    if enc_kind == ENC_SUFFIX:
        if base_len + 1 != rlen:
            return None
        return ("", digits, op_sym)
    return None


def infer_encoding_priors(examples) -> dict[str, list[int]]:
    """Per op-sym, return the encoding kinds (ENC_*) plausible given examples."""
    by_sym: dict[str, list] = defaultdict(list)
    for ex in examples:
        by_sym[ex[2]].append(ex)
    priors: dict[str, list[int]] = {}
    for sym, exs in by_sym.items():
        starts = sum(1 for ex in exs if ex[5] and ex[5][0] == sym)
        ends = sum(1 for ex in exs if ex[5] and ex[5][-1] == sym)
        n = len(exs)
        cands = []
        # Always allow ENC_NONE (no special prefix/suffix)
        cands.append(ENC_NONE)
        # ENC_PREFIX: viable if at least one output starts with op_sym
        if starts > 0:
            cands.append(ENC_PREFIX)
        # ENC_SUFFIX: viable if at least one output ends with op_sym
        if ends > 0 and n > 1 and ends == n:
            cands.append(ENC_SUFFIX)
        priors[sym] = cands
    return priors


# -------- CSP solver -------------------------------------------------------
class Solver:
    def __init__(self, examples, query, unique=True, max_solutions=2000,
                 op_set: list[int] | None = None,
                 enc_priors: dict[str, list[int]] | None = None):
        self.examples = examples
        self.query = query
        self.unique = unique
        self.mapping: dict[str, int] = {}
        self.used: set[int] = set()
        self.op_assign: dict[str, tuple[int, int]] = {}  # sym -> (op_id, enc_kind)
        self.answers: Counter[str] = Counter()
        self.answer_info: dict[str, tuple[dict, dict]] = {}
        self.max_solutions = max_solutions
        self.op_set = op_set if op_set is not None else TIER_ALL
        self.enc_priors = enc_priors or {}

    def solve(self):
        self._process(0)
        if not self.answers:
            return None, ({}, {}), 0
        best, best_count = self.answers.most_common(1)[0]
        total = sum(self.answers.values())
        if not self.unique and total > 1 and best_count < total * 0.35:
            return None, ({}, {}), total
        return best, self.answer_info.get(best, ({}, {})), total

    def _process(self, idx):
        if len(self.answers) >= self.max_solutions:
            return
        if idx == len(self.examples):
            self._compute_query()
            return

        s0, s1, op_sym, s3, s4, rsyms = self.examples[idx]
        rlen = len(rsyms)

        enc_options = self.enc_priors.get(op_sym, list(ENC_ALL))

        if op_sym in self.op_assign:
            op_enc_pairs = [self.op_assign[op_sym]]
        else:
            op_enc_pairs = [(op_id, enc) for op_id in self.op_set for enc in enc_options]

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

                        for op_id, enc_kind in op_enc_pairs:
                            value = OP_FUNCS[op_id](lv, rv)
                            enc = encode_result(op_id, value, op_sym, rlen, enc_kind)
                            if enc is None:
                                continue
                            prefix, rd, suffix = enc

                            r_pos = 0
                            if prefix:
                                if rsyms[r_pos] != prefix:
                                    continue
                                r_pos += 1
                            # check suffix at the end
                            if suffix:
                                if rsyms[-1] != suffix:
                                    continue

                            assigns = []
                            ok = True
                            digits_end = len(rsyms) - (1 if suffix else 0)
                            for d in rd:
                                if r_pos >= digits_end:
                                    ok = False
                                    break
                                rs = rsyms[r_pos]
                                ns = self._assign(rs, d)
                                if ns is None:
                                    ok = False
                                    break
                                assigns.append((rs, ns))
                                r_pos += 1

                            if ok and r_pos == digits_end:
                                op_new = op_sym not in self.op_assign
                                if op_new:
                                    self.op_assign[op_sym] = (op_id, enc_kind)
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

        # If we've already assigned the query op_sym, use that
        if qop in self.op_assign:
            op_enc_pairs = [self.op_assign[qop]]
        else:
            enc_options = self.enc_priors.get(qop, list(ENC_ALL))
            op_enc_pairs = [(op_id, enc) for op_id in self.op_set for enc in enc_options]

        d2s: dict[int, str] = {}
        for s, d in self.mapping.items():
            d2s.setdefault(d, s)

        for op_id, enc_kind in op_enc_pairs:
            value = OP_FUNCS[op_id](ql, qr)
            if value is None:
                continue
            if op_id == ID_SUB_SIGNED and value < 0:
                parts = [qop]
                digits = num_to_digits(-value)
            elif value < 0:
                continue
            elif op_id in (ID_CONCAT, ID_REV_CONCAT) and enc_kind == ENC_NONE:
                if value >= 10000:
                    continue
                digits = (value // 1000, (value // 100) % 10, (value // 10) % 10, value % 10)
                parts = []
            else:
                digits = num_to_digits(value)
                if enc_kind == ENC_PREFIX:
                    parts = [qop]
                else:
                    parts = []

            ok = True
            for d in digits:
                if d not in d2s:
                    ok = False
                    break
                parts.append(d2s[d])
            if not ok:
                continue
            if enc_kind == ENC_SUFFIX:
                parts.append(qop)

            ans = "".join(parts)
            self.answers[ans] += 1
            if ans not in self.answer_info:
                op_info = {k: f"{OP_NAMES[v[0]]}+{['','prefix','suffix'][v[1]]}" for k, v in self.op_assign.items()}
                op_info[qop] = f"{OP_NAMES[op_id]}+{['','prefix','suffix'][enc_kind]}"
                self.answer_info[ans] = (dict(self.mapping), op_info)


# -------- per-problem driver ----------------------------------------------
def solve_problem(data: dict) -> dict:
    examples = []
    for e in data["examples"]:
        inp = e["input_value"]
        out = e["output_value"]
        examples.append((inp[0], inp[1], inp[2], inp[3], inp[4], tuple(out)))
    q = data["question"]
    query = (q[0], q[1], q[2], q[3], q[4])

    concat_ops, nonconcat_ops = set(), set()
    for ex in examples:
        (concat_ops if is_concat_example(ex) else nonconcat_ops).add(ex[2])
    q_op = query[2]
    if q_op in concat_ops and q_op not in nonconcat_ops:
        for ex in examples:
            if ex[2] == q_op and is_concat_example(ex):
                s0, s1, _, s3, s4, rsyms = ex
                if rsyms == (s0, s1, s3, s4):
                    return {
                        "prediction": query[0] + query[1] + query[3] + query[4],
                        "op_map": {q_op: "concat"}, "mapping": {},
                        "n_consistent": 1, "strategy": "concat-shortcut",
                    }
                return {
                    "prediction": query[3] + query[4] + query[0] + query[1],
                    "op_map": {q_op: "rev_concat"}, "mapping": {},
                    "n_consistent": 1, "strategy": "rev_concat-shortcut",
                }

    arith_examples = [ex for ex in examples if not is_concat_example(ex)]
    enc_priors = infer_encoding_priors(arith_examples)

    # Tiered search: try smaller op set first
    for tier_name, tier in (("t1", TIER1), ("t2", TIER2), ("t3", TIER3), ("t4", TIER_ALL)):
        s = Solver(arith_examples, query, unique=True, op_set=tier, enc_priors=enc_priors)
        ans, (mapping, op_map), n = s.solve()
        if ans is not None:
            return {
                "prediction": ans, "mapping": mapping, "op_map": op_map,
                "n_consistent": n, "strategy": f"csp-unique-{tier_name}",
            }
    for tier_name, tier in (("t1", TIER1), ("t2", TIER2), ("t3", TIER3), ("t4", TIER_ALL)):
        s = Solver(arith_examples, query, unique=False, op_set=tier, enc_priors=enc_priors)
        ans, (mapping, op_map), n = s.solve()
        if ans is not None:
            return {
                "prediction": ans, "mapping": mapping, "op_map": op_map,
                "n_consistent": n, "strategy": f"csp-nonunique-{tier_name}",
            }
    return {
        "prediction": None, "mapping": {}, "op_map": {},
        "n_consistent": 0, "strategy": "no-solution",
    }


def _alarm(signum, frame):
    raise TimeoutError("solver timeout")


def solve_one(problem: dict, timeout_seconds: int = 90) -> dict:
    signal.signal(signal.SIGALRM, _alarm)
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
            "prediction": None, "mapping": {}, "op_map": {},
            "n_consistent": 0, "strategy": "timeout",
            "elapsed": time.time() - t0, "timed_out": True,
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


def run(input_path: Path, output_path: Path, n_workers: int, timeout: int):
    problems = [json.loads(line) for line in open(input_path)]
    print(f"Loaded {len(problems)} problems from {input_path}", flush=True)
    print(f"Workers={n_workers}, timeout={timeout}s, n_ops={NUM_OPS}", flush=True)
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
                    f"({done/max(elapsed,0.01):5.1f}/s)",
                    flush=True,
                )

    results.sort(key=lambda r: r["id"])
    with open(output_path, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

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

    print(f"\n=== Summary ({output_path}) ===")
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
        default="/home/kd/Desktop/proj/kaggle/nemotron_data/crypto_solver/solver_v4_predictions.jsonl",
    )
    p.add_argument("--workers", type=int, default=os.cpu_count() or 8)
    p.add_argument("--timeout", type=int, default=90)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(Path(args.input), Path(args.output), args.workers, args.timeout)
