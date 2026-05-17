"""
V6 — parameterized program enumeration.

The "rule library" is generated from a small DSL with these axes:
  L_kind, R_kind, op, mul_K, add_C, mod_M, encoding

This produces ~6,000 candidate programs. Per problem, prune by output-length
compatibility, then run the CSP looking for ANY (program, digit_mapping)
consistent with all examples (not just question-correct).

The goal here is example-fitting: we report `fit=True` whenever the CSP finds
a consistent mapping. Whether the question prediction matches gold is a
separate field (`verified`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path


# -------- helpers ----------------------------------------------------------
def num_to_digits(n):
    if n is None or n < 0:
        return None
    if n == 0:
        return (0,)
    out = []
    while n > 0:
        out.append(n % 10)
        n //= 10
    return tuple(reversed(out))


def is_concat_example(ex):
    s0, s1, _op, s3, s4, rsyms = ex
    return rsyms == (s0, s1, s3, s4) or rsyms == (s3, s4, s0, s1)


# -------- DSL: how to compute L / R values from digits --------------------
# Each L_kind/R_kind is a function (d0, d1, d3, d4) -> int (or None)
def _Lint(d0, d1, d3, d4): return d0 * 10 + d1
def _Lswap(d0, d1, d3, d4): return d1 * 10 + d0
def _Lsum(d0, d1, d3, d4): return d0 + d1
def _Lprod(d0, d1, d3, d4): return d0 * d1
def _Lxor(d0, d1, d3, d4): return d0 ^ d1
def _L_d0(d0, d1, d3, d4): return d0
def _L_d1(d0, d1, d3, d4): return d1

def _Rint(d0, d1, d3, d4): return d3 * 10 + d4
def _Rswap(d0, d1, d3, d4): return d4 * 10 + d3
def _Rsum(d0, d1, d3, d4): return d3 + d4
def _Rprod(d0, d1, d3, d4): return d3 * d4
def _Rxor(d0, d1, d3, d4): return d3 ^ d4
def _R_d3(d0, d1, d3, d4): return d3
def _R_d4(d0, d1, d3, d4): return d4

L_FUNCS = [
    ("L",      _Lint),
    ("Lsw",    _Lswap),
    ("Lsum",   _Lsum),
    ("Lprod",  _Lprod),
    ("d0",     _L_d0),
    ("d1",     _L_d1),
]
R_FUNCS = [
    ("R",      _Rint),
    ("Rsw",    _Rswap),
    ("Rsum",   _Rsum),
    ("Rprod",  _Rprod),
    ("d3",     _R_d3),
    ("d4",     _R_d4),
]

# -------- combine ops ------------------------------------------------------
def _safe_div(a, b): return None if b == 0 else a // b
def _safe_mod(a, b): return None if b == 0 else a % b


COMBINES = [
    ("add",  lambda a, b: a + b),
    ("sub",  lambda a, b: a - b),          # signed; encoding takes care of negative
    ("abs",  lambda a, b: abs(a - b)),
    ("mul",  lambda a, b: a * b),
    ("div",  _safe_div),
    ("mod",  _safe_mod),
    ("min",  lambda a, b: min(a, b)),
    ("max",  lambda a, b: max(a, b)),
    ("xor",  lambda a, b: a ^ b),
    ("band", lambda a, b: a & b),
    ("bor",  lambda a, b: a | b),
    ("gcd",  math.gcd),
    ("left", lambda a, b: a),
    ("rite", lambda a, b: b),
]


# -------- encoding ---------------------------------------------------------
# ENC 0: direct digits of value (value must be >= 0)
# ENC 1: op-prefix when value < 0 (negative results show op_sym literal then |value|)
# ENC 2: op-prefix always (value must be >= 0; output = op_sym + digits)
# ENC 3: op-suffix always (output = digits + op_sym)
ENC_DIRECT, ENC_PREFIX_NEG, ENC_PREFIX_ALL, ENC_SUFFIX = 0, 1, 2, 3


# -------- rule generator ---------------------------------------------------
def gen_rules():
    """Yield (name, function(d0,d1,d3,d4,op_sym) -> result_tuple or None).
    Trimmed to ~400 high-value rules to keep CSP runtime reasonable."""
    # Tier 1: standard L op R for top L/R and all combines
    L_top = L_FUNCS[:2]  # L, Lsw
    R_top = R_FUNCS[:2]  # R, Rsw
    for (lname, lfn), (rname, rfn) in product(L_top, R_top):
        for (cname, cfn) in COMBINES:
            for enc in (ENC_DIRECT, ENC_PREFIX_NEG):
                yield _make_rule(lname, lfn, rname, rfn, cname, cfn, 1, 0, 0, enc)

    # Tier 2: ±k offsets for add/sub/abs/mul on L, R variants
    combines_top = [c for c in COMBINES if c[0] in ("add", "sub", "abs", "mul")]
    for (lname, lfn), (rname, rfn) in product(L_top, R_top):
        for (cname, cfn) in combines_top:
            for C in range(-9, 10):
                if C == 0: continue
                yield _make_rule(lname, lfn, rname, rfn, cname, cfn, 1, C, 0, ENC_DIRECT)

    # Tier 3: multiplicative constants (most-likely K values)
    for (lname, lfn), (rname, rfn) in product(L_top, R_top):
        for (cname, cfn) in combines_top:
            for K in (2, 3, 5, 10, 11):
                yield _make_rule(lname, lfn, rname, rfn, cname, cfn, K, 0, 0, ENC_DIRECT)

    # Tier 4: mod variants
    for (lname, lfn), (rname, rfn) in product(L_top, R_top):
        for (cname, cfn) in combines_top:
            for M in (10, 25, 50, 100, 1000):
                yield _make_rule(lname, lfn, rname, rfn, cname, cfn, 1, 0, M, ENC_DIRECT)

    # Tier 5: digit-source variants (Lsum, Lprod) with main combines
    for (lname, lfn) in L_FUNCS[2:4]:  # Lsum, Lprod
        for (rname, rfn) in R_FUNCS[:2]:  # R, Rsw
            for (cname, cfn) in combines_top:
                yield _make_rule(lname, lfn, rname, rfn, cname, cfn, 1, 0, 0, ENC_DIRECT)
    for (rname, rfn) in R_FUNCS[2:4]:  # Rsum, Rprod
        for (lname, lfn) in L_FUNCS[:2]:  # L, Lsw
            for (cname, cfn) in combines_top:
                yield _make_rule(lname, lfn, rname, rfn, cname, cfn, 1, 0, 0, ENC_DIRECT)

    # Tier 6: constant-R variants (e.g., L + 7, L * 5)
    for (lname, lfn) in L_FUNCS[:2]:
        for (cname, cfn) in [c for c in COMBINES if c[0] in ("add", "sub", "abs", "mul", "mod", "div", "xor")]:
            for k in (1, 2, 3, 5, 7, 10, 11, 50, 100):
                yield _make_rule(lname, lfn, f"const{k}", (lambda *a, k=k: k), cname, cfn, 1, 0, 0, ENC_DIRECT)

    # Tier 7: per-digit pair rules (length-2 output)
    digit_funcs = [
        ("p", lambda a, b: (a + b) % 10),
        ("m", lambda a, b: (a - b) % 10),
        ("x", lambda a, b: a ^ b),
        ("a", lambda a, b: max(a, b) % 10),
        ("b", lambda a, b: min(a, b) % 10),
    ]
    for n1, f1 in digit_funcs:
        for n2, f2 in digit_funcs:
            def make(f1=f1, f2=f2):
                def rule(d0, d1, d3, d4, op):
                    try:
                        return (f1(d0, d3), f2(d1, d4))
                    except Exception:
                        return None
                return rule
            yield (f"dp_{n1}_{n2}", make())
            def make2(f1=f1, f2=f2):
                def rule(d0, d1, d3, d4, op):
                    try:
                        return (f1(d0, d4), f2(d1, d3))
                    except Exception:
                        return None
                return rule
            yield (f"dx_{n1}_{n2}", make2())


def _make_rule(lname, lfn, rname, rfn, cname, cfn, K, C, M, enc):
    name = f"({lname}{cname}{rname})"
    if K != 1: name += f"*{K}"
    if C != 0: name += f"+{C}" if C > 0 else f"{C}"
    if M != 0: name += f"%{M}"
    if enc == ENC_PREFIX_NEG: name += "[neg-prefix]"
    elif enc == ENC_PREFIX_ALL: name += "[always-prefix]"
    elif enc == ENC_SUFFIX: name += "[suffix]"

    def rule(d0, d1, d3, d4, op):
        try:
            L = lfn(d0, d1, d3, d4)
            R = rfn(d0, d1, d3, d4)
            v = cfn(L, R)
        except Exception:
            return None
        if v is None:
            return None
        v *= K
        v += C
        if M:
            v = v % M
        # encoding
        if enc == ENC_DIRECT:
            if v < 0: return None
            return num_to_digits(v)
        if enc == ENC_PREFIX_NEG:
            if v >= 0:
                return num_to_digits(v)
            nd = num_to_digits(-v)
            if nd is None: return None
            return (op,) + nd
        if enc == ENC_PREFIX_ALL:
            if v < 0: return None
            nd = num_to_digits(v)
            if nd is None: return None
            return (op,) + nd
        if enc == ENC_SUFFIX:
            if v < 0: return None
            nd = num_to_digits(v)
            if nd is None: return None
            return nd + (op,)
        return None
    return (name, rule)


def _per_position_rule(funcs):
    def rule(d0, d1, d3, d4, op):
        out = []
        for f in funcs:
            d = f(d0, d1, d3, d4)
            if d < 0 or d > 9: return None
            out.append(d)
        return tuple(out)
    return rule


# Materialize rule list once at module load
RULES = list(gen_rules())
RULE_NAMES = [r[0] for r in RULES]
RULE_FUNCS = [r[1] for r in RULES]
NUM_RULES = len(RULES)

# Precompute per-rule output-shape signature: set of (length, has_op_prefix)
# Sample over a small grid of (d0,d1,d3,d4) and a representative op_sym.
def _compute_rule_signatures():
    sigs: list[tuple[set, bool]] = []
    samples = [(d0, d1, d3, d4) for d0 in (0, 3, 7, 9) for d1 in (1, 4, 8) for d3 in (0, 5, 9) for d4 in (2, 6, 9)]
    for fn in RULE_FUNCS:
        lens = set()
        has_prefix = False
        for d0, d1, d3, d4 in samples:
            try:
                r = fn(d0, d1, d3, d4, "?")
            except Exception:
                r = None
            if r is None or len(r) == 0:
                continue
            if isinstance(r[0], str):
                has_prefix = True
                lens.add(len(r))
            elif isinstance(r[-1], str):
                lens.add(len(r))
            else:
                lens.add(len(r))
        sigs.append((lens, has_prefix))
    return sigs

RULE_SIG_LENS, RULE_SIG_PREFIX = zip(*[(s[0], s[1]) for s in _compute_rule_signatures()])
RULE_SIG_LENS = list(RULE_SIG_LENS)
RULE_SIG_PREFIX = list(RULE_SIG_PREFIX)


# -------- CSP solver -------------------------------------------------------
class TimeBudgetExceeded(Exception):
    pass


class Solver:
    def __init__(self, examples, query, unique=True, max_solutions=200,
                 rule_ids=None, deadline=None):
        self.examples = examples
        self.query = query
        self.unique = unique
        self.mapping = {}
        self.used = set()
        self.op_assign = {}
        self.answers = Counter()
        self.answer_info = {}
        self.max_solutions = max_solutions
        self.rule_ids = rule_ids if rule_ids is not None else list(range(NUM_RULES))
        self.deadline = deadline
        self._ck = 0
        self.fit_found = False  # True as soon as we find ANY consistent mapping

    def _check_deadline(self):
        self._ck += 1
        if self._ck & 0x3FF: return
        if self.deadline is not None and time.time() > self.deadline:
            raise TimeBudgetExceeded()

    def solve(self):
        try:
            self._process(0)
        except TimeBudgetExceeded:
            pass
        if not self.answers:
            return None, ({}, {}), 0
        best, best_count = self.answers.most_common(1)[0]
        return best, self.answer_info.get(best, ({}, {})), sum(self.answers.values())

    def _process(self, idx):
        self._check_deadline()
        if self.answers and len(self.answers) >= self.max_solutions:
            return
        if idx == len(self.examples):
            self._compute_query()
            return

        s0, s1, op_sym, s3, s4, rsyms = self.examples[idx]
        rlen = len(rsyms)
        rules_to_try = (
            [self.op_assign[op_sym]] if op_sym in self.op_assign
            else self.rule_ids
        )

        for d0 in self._vals(s0):
            n0 = self._assign(s0, d0)
            if n0 is None: continue
            for d1 in self._vals(s1):
                n1 = self._assign(s1, d1)
                if n1 is None: continue
                for d3 in self._vals(s3):
                    n3 = self._assign(s3, d3)
                    if n3 is None: continue
                    for d4 in self._vals(s4):
                        n4 = self._assign(s4, d4)
                        if n4 is None: continue

                        for rule_id in rules_to_try:
                            try:
                                r = RULE_FUNCS[rule_id](d0, d1, d3, d4, op_sym)
                            except Exception:
                                r = None
                            if r is None or len(r) == 0: continue
                            if isinstance(r[0], str):
                                prefix = r[0]; digits = r[1:]
                            else:
                                prefix = ""; digits = r
                            # Also check for suffix encoding
                            suffix = ""
                            # detect: rule may return tuple ending with str
                            if digits and isinstance(digits[-1], str):
                                suffix = digits[-1]; digits = digits[:-1]
                            r_pos = 0
                            if prefix:
                                if not rsyms or rsyms[r_pos] != prefix:
                                    continue
                                r_pos += 1
                            n_target = rlen - r_pos - (1 if suffix else 0)
                            if n_target != len(digits) or n_target < 0:
                                continue
                            if suffix and rsyms[-1] != suffix:
                                continue
                            assigns = []
                            ok = True
                            for d in digits:
                                rs = rsyms[r_pos]
                                ns = self._assign(rs, d)
                                if ns is None:
                                    ok = False
                                    break
                                assigns.append((rs, ns))
                                r_pos += 1

                            if ok:
                                op_new = op_sym not in self.op_assign
                                if op_new:
                                    self.op_assign[op_sym] = rule_id
                                self._process(idx + 1)
                                if op_new:
                                    del self.op_assign[op_sym]

                            for rs, ns in reversed(assigns):
                                self._undo(rs, ns)

                            if self.answers and len(self.answers) >= self.max_solutions:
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
        d0, d1 = self.mapping[qs0], self.mapping[qs1]
        d3, d4 = self.mapping[qs3], self.mapping[qs4]

        rule_cand = (
            [self.op_assign[qop]] if qop in self.op_assign
            else self.rule_ids
        )
        d2s = {}
        for s, d in self.mapping.items():
            d2s.setdefault(d, s)

        for rule_id in rule_cand:
            try:
                r = RULE_FUNCS[rule_id](d0, d1, d3, d4, qop)
            except Exception:
                continue
            if r is None or len(r) == 0: continue
            if isinstance(r[0], str):
                parts = [r[0]]; digits = r[1:]
            else:
                parts = []; digits = r
            suffix = ""
            if digits and isinstance(digits[-1], str):
                suffix = digits[-1]; digits = digits[:-1]
            ok = True
            for d in digits:
                if d not in d2s:
                    ok = False
                    break
                parts.append(d2s[d])
            if not ok:
                continue
            if suffix:
                parts.append(suffix)
            ans = "".join(parts)
            self.answers[ans] += 1
            if ans not in self.answer_info:
                op_info = {k: RULE_NAMES[v] for k, v in self.op_assign.items()}
                op_info[qop] = RULE_NAMES[rule_id]
                self.answer_info[ans] = (dict(self.mapping), op_info)


def solve_problem(data, total_budget_s=30):
    examples = []
    for e in data["examples"]:
        inp = e["input_value"]
        out = e["output_value"]
        examples.append((inp[0], inp[1], inp[2], inp[3], inp[4], tuple(out)))
    q = data["question"]
    query = (q[0], q[1], q[2], q[3], q[4])

    arith = [ex for ex in examples if not is_concat_example(ex)]

    # Pre-filter rules by precomputed length+prefix signatures.
    op_rule_pool: dict[str, list[int]] = {}
    for ex in arith:
        op_sym = ex[2]
        if op_sym in op_rule_pool: continue
        obs_lens = {len(arith_ex[5]) for arith_ex in arith if arith_ex[2] == op_sym}
        starts_with_sym = sum(1 for ex2 in arith if ex2[2] == op_sym and ex2[5] and ex2[5][0] == op_sym)
        n_ex = sum(1 for ex2 in arith if ex2[2] == op_sym)
        all_prefix = (n_ex > 0 and starts_with_sym == n_ex)
        pool = []
        for rid in range(NUM_RULES):
            if not (RULE_SIG_LENS[rid] & obs_lens):
                continue
            if all_prefix and not RULE_SIG_PREFIX[rid]:
                continue
            pool.append(rid)
        op_rule_pool[op_sym] = pool

    # Combine: each op's rule pool intersected with the union
    rule_ids_union = sorted(set().union(*op_rule_pool.values())) if op_rule_pool else list(range(NUM_RULES))

    deadline = time.time() + total_budget_s
    s = Solver(arith, query, unique=True, rule_ids=rule_ids_union, deadline=deadline)
    ans, (mapping, op_map), n = s.solve()
    if ans is not None:
        return {"prediction": ans, "mapping": mapping, "op_map": op_map,
                "n_consistent": n, "strategy": "csp-unique", "fit": True}
    s = Solver(arith, query, unique=False, rule_ids=rule_ids_union, deadline=deadline)
    ans, (mapping, op_map), n = s.solve()
    if ans is not None:
        return {"prediction": ans, "mapping": mapping, "op_map": op_map,
                "n_consistent": n, "strategy": "csp-nonunique", "fit": True}
    return {"prediction": None, "mapping": {}, "op_map": {},
            "n_consistent": 0, "strategy": "no-fit", "fit": False}


def solve_one(problem, budget=30):
    t0 = time.time()
    try:
        result = solve_problem(problem, total_budget_s=budget)
    except Exception as exc:
        result = {"prediction": None, "mapping": {}, "op_map": {},
                  "n_consistent": 0, "strategy": f"error:{exc}", "fit": False}
    result["elapsed"] = time.time() - t0
    result["id"] = problem["id"]
    result["category"] = problem["category"]
    result["gold"] = problem.get("answer")
    result["model_correct"] = problem.get("model_correct")
    result["verified"] = (result.get("prediction") == result["gold"])
    return result


def run(input_path, output_path, n_workers, budget_s):
    problems = [json.loads(line) for line in open(input_path)]
    print(f"Loaded {len(problems)} problems. Workers={n_workers}. Budget={budget_s}s/problem.", flush=True)
    print(f"Rule library size: {NUM_RULES}", flush=True)
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futures = [pool.submit(solve_one, p, budget_s) for p in problems]
        done = 0
        for fut in as_completed(futures):
            res = fut.result()
            results.append(res)
            done += 1
            if done % 50 == 0 or done == len(problems):
                el = time.time() - t0
                results.sort(key=lambda r: r["id"])
                with open(output_path, "w") as f:
                    for r in results:
                        f.write(json.dumps(r) + "\n")
                fit = sum(1 for r in results if r.get("fit"))
                ver = sum(1 for r in results if r.get("verified"))
                print(f"[{done}/{len(problems)}] {el:6.1f}s | fit={fit} ({fit/done*100:.1f}%) | verified={ver}", flush=True)

    results.sort(key=lambda r: r["id"])
    with open(output_path, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    by_cat = {}
    for r in results:
        c = r["category"]
        bc = by_cat.setdefault(c, Counter())
        bc["total"] += 1
        if r.get("fit"): bc["fit"] += 1
        if r["verified"]: bc["ver"] += 1
    print(f"\n=== V6 Summary ===")
    print(f"{'Category':<22} {'Total':>6} {'Fit':>6} {'Fit%':>7} {'Verified':>10}")
    for cat, c in sorted(by_cat.items()):
        print(f"{cat:<22} {c['total']:>6} {c['fit']:>6} {c['fit']/c['total']*100:>6.1f}% {c['ver']:>10}")
    print(f"Total elapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="/home/kd/Desktop/proj/kaggle/nemotron_data/crypto_solver/all_cryptarithm.jsonl")
    p.add_argument("--output", default="/home/kd/Desktop/proj/kaggle/nemotron_data/crypto_solver/solver_v6_predictions.jsonl")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 8)
    p.add_argument("--budget", type=int, default=30)
    args = p.parse_args()
    run(Path(args.input), Path(args.output), args.workers, args.budget)
