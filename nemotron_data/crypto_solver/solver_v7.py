"""
V7 — Major fixes & expansion of V5b/V6:

1. **Query-decoupled example fit**: A fit is any (digit_map, op_rule_map)
   satisfying ALL examples — independent of whether the question can be predicted.
   V5b's CSP required the query's symbols to be assigned; that caused 193/316 stuck
   problems to be wrongly reported as 'no-solution' even though example-fits existed.
2. **No filtering**: every rule is tried for every op-symbol. No output-shape
   signature pre-filter. The only stopping criterion is the cooperative wall-clock
   deadline.
3. **Bigger rule space**: V5b's 43 rules + new families:
   - Position-based concat (k=1..5 output) over {d0,d1,d3,d4}
   - Per-position digit formulas (mod-10 ops on digit cross-pairs)
   - Parameterized arithmetic: K1*L + K2*R + C with various K, C
   - Sub_signed_any: op-sym as negative-prefix for any operator
   - Compound 2-step expressions (L op1 K1) op2 (R op2 K2)
4. **Parallel**: all 48 cores via ProcessPoolExecutor; incremental writes.

Strategy fields in output:
- "fit-example-only": found digit_map+op_rule_map but query symbols unmapped
- "fit-query-pred":   above + question answer predicted
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path


# -------- digit helpers ---------------------------------------------------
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


# -------- rule builders ---------------------------------------------------
def make_arith(op_fn, swap_l=False, swap_r=False, offset=0, mod=None,
               sign_prefix=False):
    def rule(d0, d1, d3, d4, op):
        a = (d1 * 10 + d0) if swap_l else (d0 * 10 + d1)
        b = (d4 * 10 + d3) if swap_r else (d3 * 10 + d4)
        try:
            v = op_fn(a, b)
        except Exception:
            return None
        if v is None:
            return None
        v += offset
        if sign_prefix:
            if v >= 0:
                return num_to_digits(v)
            nd = num_to_digits(-v)
            if nd is None:
                return None
            return (op,) + nd
        if mod is not None:
            v = v % mod
        return num_to_digits(v)
    return rule


def make_signed_arith(op_fn, swap_l=False, swap_r=False, offset=0):
    return make_arith(op_fn, swap_l=swap_l, swap_r=swap_r, offset=offset,
                       sign_prefix=True)


def safe_div(a, b): return None if b == 0 else a // b
def safe_mod(a, b): return None if b == 0 else a % b


# -------- concat / position rules ----------------------------------------
def make_position_rule(positions):
    # positions: tuple of indices into [d0, d1, d3, d4]; -1 means literal op
    def rule(d0, d1, d3, d4, op):
        vals = [d0, d1, d3, d4]
        out = []
        for p in positions:
            if p == -1:
                out.append(op)
            else:
                out.append(vals[p])
        return tuple(out)
    return rule


# -------- per-position digit-formula rules -------------------------------
def make_dpos_rule(spec):
    # spec: tuple of operations per output digit position
    # Each op is one of:
    #   ('const', i)            -> value = digit at position i in [d0,d1,d3,d4]
    #   ('sum', i, j)           -> (vals[i] + vals[j]) % 10
    #   ('diff', i, j)          -> abs(vals[i] - vals[j])
    #   ('xor', i, j)           -> vals[i] ^ vals[j]
    #   ('and', i, j)           -> vals[i] & vals[j]
    #   ('or', i, j)            -> vals[i] | vals[j]
    #   ('max', i, j)           -> max(vals[i], vals[j])
    #   ('min', i, j)           -> min(vals[i], vals[j])
    #   ('mul10', i, j)         -> (vals[i]*vals[j]) % 10
    #   ('sum_p1', i, j)        -> (vals[i]+vals[j]+1) % 10
    #   ('sum_m1', i, j)        -> (vals[i]+vals[j]-1) % 10  (clipped >=0)
    def rule(d0, d1, d3, d4, op):
        vals = [d0, d1, d3, d4]
        out = []
        for s in spec:
            tag = s[0]
            if tag == 'const':
                out.append(vals[s[1]])
            elif tag == 'sum':
                out.append((vals[s[1]] + vals[s[2]]) % 10)
            elif tag == 'diff':
                out.append(abs(vals[s[1]] - vals[s[2]]))
            elif tag == 'xor':
                v = vals[s[1]] ^ vals[s[2]]
                if v > 9: return None
                out.append(v)
            elif tag == 'and':
                v = vals[s[1]] & vals[s[2]]
                out.append(v)
            elif tag == 'or':
                v = vals[s[1]] | vals[s[2]]
                if v > 9: return None
                out.append(v)
            elif tag == 'max':
                out.append(max(vals[s[1]], vals[s[2]]))
            elif tag == 'min':
                out.append(min(vals[s[1]], vals[s[2]]))
            elif tag == 'mul10':
                out.append((vals[s[1]] * vals[s[2]]) % 10)
            elif tag == 'sum_p1':
                out.append((vals[s[1]] + vals[s[2]] + 1) % 10)
            elif tag == 'sum_m1':
                v = vals[s[1]] + vals[s[2]] - 1
                if v < 0: v += 10
                out.append(v % 10)
            else:
                return None
        return tuple(out)
    return rule


# -------- compound rules: L op K + R op K --------------------------------
def make_compound_lk_rk(lf, rf, combine, swap_l=False, swap_r=False, mod=None):
    def rule(d0, d1, d3, d4, op):
        L = (d1 * 10 + d0) if swap_l else (d0 * 10 + d1)
        R = (d4 * 10 + d3) if swap_r else (d3 * 10 + d4)
        try:
            v = combine(lf(L), rf(R))
        except Exception:
            return None
        if v is None or v < 0:
            return None
        if mod is not None:
            v = v % mod
        return num_to_digits(v)
    return rule


# -------- build rule registry --------------------------------------------
def build_rule_registry():
    rules = []  # list of (name, fn)

    # ------ 1. Core arithmetic ------------------------------------------
    rules.append(("add", make_arith(lambda a, b: a + b)))
    rules.append(("sub_signed", make_signed_arith(lambda a, b: a - b)))
    rules.append(("abs_diff", make_arith(lambda a, b: abs(a - b))))
    rules.append(("mul", make_arith(lambda a, b: a * b)))
    rules.append(("left", make_arith(lambda a, b: a)))
    rules.append(("right", make_arith(lambda a, b: b)))
    rules.append(("mod", make_arith(safe_mod)))
    rules.append(("floor_div", make_arith(safe_div)))
    rules.append(("min", make_arith(lambda a, b: min(a, b))))
    rules.append(("max", make_arith(lambda a, b: max(a, b))))
    rules.append(("gcd", make_arith(math.gcd)))
    rules.append(("bit_and", make_arith(lambda a, b: a & b)))
    rules.append(("bit_or", make_arith(lambda a, b: a | b)))
    rules.append(("bit_xor", make_arith(lambda a, b: a ^ b)))

    # ------ 2. Swap variants of common ops -----------------------------
    for sl in (False, True):
        for sr in (False, True):
            tag = f"_s{'L' if sl else ''}{'R' if sr else ''}"
            if not sl and not sr:
                continue
            rules.append((f"add{tag}", make_arith(lambda a, b: a+b, swap_l=sl, swap_r=sr)))
            rules.append((f"abs{tag}", make_arith(lambda a, b: abs(a-b), swap_l=sl, swap_r=sr)))
            rules.append((f"mul{tag}", make_arith(lambda a, b: a*b, swap_l=sl, swap_r=sr)))
            rules.append((f"sub_signed{tag}", make_signed_arith(lambda a, b: a-b, swap_l=sl, swap_r=sr)))

    # ------ 3. Offsets +/- 1, +/- 2 ------------------------------------
    for off in (-2, -1, 1, 2):
        sfx = f"{'p' if off>0 else 'm'}{abs(off)}"
        rules.append((f"add_{sfx}", make_arith(lambda a, b: a+b, offset=off)))
        rules.append((f"mul_{sfx}", make_arith(lambda a, b: a*b, offset=off)))
        rules.append((f"abs_{sfx}", make_arith(lambda a, b: abs(a-b), offset=off)))

    # ------ 4. K1*L + K2*R + C ------------------------------------------
    for K1 in (-2, -1, 0, 1, 2, 3):
        for K2 in (-2, -1, 0, 1, 2, 3):
            if K1 == 0 and K2 == 0:
                continue
            if abs(K1) == 1 and abs(K2) == 1 and K1*K2 in (1, -1):
                # already covered by add/abs/sub
                pass
            for C in (-1, 0, 1):
                rules.append((
                    f"lin_K1{K1}_K2{K2}_C{C}",
                    make_arith(lambda a, b, K1=K1, K2=K2, C=C: K1*a + K2*b + C),
                ))
                rules.append((
                    f"lin_K1{K1}_K2{K2}_C{C}_signed",
                    make_signed_arith(lambda a, b, K1=K1, K2=K2, C=C: K1*a + K2*b + C),
                ))

    # ------ 5. Mod variants --------------------------------------------
    for mod in (10, 100, 1000):
        rules.append((f"add_mod{mod}", make_arith(lambda a, b: a+b, mod=mod)))
        rules.append((f"mul_mod{mod}", make_arith(lambda a, b: a*b, mod=mod)))
        rules.append((f"abs_mod{mod}", make_arith(lambda a, b: abs(a-b), mod=mod)))

    # ------ 6. Position-based concat (output lengths 1..6) -------------
    # Each output position chooses from indices {0,1,2,3} = [d0,d1,d3,d4]
    from itertools import product
    for k in (1, 2, 3, 4, 5, 6):
        # Don't enumerate all 4^k — too many. Pick interesting subsets:
        # - all permutations of full {0,1,2,3} (k=4) -> 24
        # - operand pairs in different order (k=4) -> 8 (subsets of 4 ordered)
        # - subsets of size k
        seen = set()
        if k == 4:
            from itertools import permutations
            for perm in permutations([0, 1, 2, 3]):
                if perm in seen: continue
                seen.add(perm)
                rules.append((f"concat_pos{''.join(map(str, perm))}",
                              make_position_rule(perm)))
        elif k <= 3:
            for combo in product([0, 1, 2, 3], repeat=k):
                if combo in seen: continue
                seen.add(combo)
                rules.append((f"concat_pos{''.join(map(str, combo))}",
                              make_position_rule(combo)))
        else:  # k = 5, 6 — only "duplication" patterns
            # Common duplications: dXdYdXdYdZ etc. Limit count.
            # All 4^5 = 1024 is too many. Let's pick patterns that include all 4 positions.
            for combo in product([0, 1, 2, 3], repeat=k):
                if len(set(combo)) < 3:  # require at least 3 distinct positions
                    continue
                if combo in seen: continue
                seen.add(combo)
                rules.append((f"concat_pos{''.join(map(str, combo))}",
                              make_position_rule(combo)))

    # ------ 7. Per-position digit formulas (output lengths 2..4) ------
    # For each position, choose one of these ops:
    ops_2arg = ['sum', 'diff', 'xor', 'and', 'or', 'max', 'min', 'mul10',
                'sum_p1', 'sum_m1']
    pairs = [(0, 2), (0, 3), (1, 2), (1, 3), (0, 1), (2, 3), (1, 2), (0, 2)]
    # Generate per-position specs for output lengths 2, 3
    # k=2: pos0=op_a(pair_a), pos1=op_b(pair_b)
    # Too many combinations — restrict to "homogeneous" rules where same op is used per position
    for op_tag in ops_2arg:
        # k=2: (d0,d3)+(d1,d4)
        rules.append((f"dpos2_{op_tag}_xy",
                      make_dpos_rule([(op_tag, 0, 2), (op_tag, 1, 3)])))
        # k=2: (d0,d4)+(d1,d3)
        rules.append((f"dpos2_{op_tag}_cross",
                      make_dpos_rule([(op_tag, 0, 3), (op_tag, 1, 2)])))
        # k=3: with one constant
        for idx in range(4):
            spec3a = [('const', idx), (op_tag, 0, 2), (op_tag, 1, 3)]
            rules.append((f"dpos3_const{idx}_{op_tag}_xy",
                          make_dpos_rule(spec3a)))
            spec3b = [(op_tag, 0, 2), (op_tag, 1, 3), ('const', idx)]
            rules.append((f"dpos3_{op_tag}_xy_const{idx}",
                          make_dpos_rule(spec3b)))

    # ------ 8. Single-digit results: f(L, R) -> 1 digit ----------------
    # f returns a value 0..9
    for fn_name, fn in [
        ('mod10_sum', lambda a, b: (a + b) % 10),
        ('mod10_mul', lambda a, b: (a * b) % 10),
        ('mod10_diff', lambda a, b: abs(a - b) % 10),
        ('last_digit_left', lambda a, b: a % 10),
        ('last_digit_right', lambda a, b: b % 10),
        ('last_digit_sum', lambda a, b: (a + b) % 10),
    ]:
        rules.append((f"single_{fn_name}", make_arith(fn)))

    # ------ 9. Compound: f(L) op f(R) ----------------------------------
    for combine_name, combine_fn in [
        ('add', lambda x, y: x + y),
        ('sub', lambda x, y: x - y),
        ('mul', lambda x, y: x * y),
    ]:
        for lf_name, lf in [
            ('plus1', lambda x: x + 1),
            ('minus1', lambda x: x - 1),
            ('times2', lambda x: 2 * x),
            ('half', lambda x: x // 2),
            ('reverse', lambda x: int(str(x).zfill(2)[::-1])),
        ]:
            for rf_name, rf in [
                ('plus1', lambda x: x + 1),
                ('minus1', lambda x: x - 1),
                ('times2', lambda x: 2 * x),
                ('half', lambda x: x // 2),
                ('reverse', lambda x: int(str(x).zfill(2)[::-1])),
                ('id', lambda x: x),
            ]:
                rules.append((
                    f"comp_{combine_name}_{lf_name}_{rf_name}",
                    make_compound_lk_rk(lf, rf, combine_fn),
                ))

    return rules


RULES = build_rule_registry()
RULE_NAMES = [r[0] for r in RULES]
RULE_FUNCS = [r[1] for r in RULES]
NUM_RULES = len(RULES)


# -------- CSP solver ------------------------------------------------------
class TimeBudgetExceeded(Exception):
    pass


class Solver:
    def __init__(self, examples, query, unique=True, max_fits=200, deadline=None):
        self.examples = examples
        self.query = query
        self.unique = unique
        self.max_fits = max_fits
        self.deadline = deadline

        self.mapping = {}
        self.used = set()
        self.op_assign = {}

        self.fit_count = 0
        self.first_fit = None  # (mapping_copy, op_map_copy)
        self.answers = Counter()
        self.answer_info = {}

        self._ck = 0

    def _check_deadline(self):
        self._ck += 1
        if self._ck & 0x3FF:
            return
        if self.deadline is not None and time.time() > self.deadline:
            raise TimeBudgetExceeded()

    def _vals(self, sym):
        if sym in self.mapping:
            return (self.mapping[sym],)
        if self.unique:
            return tuple(d for d in range(10) if d not in self.used)
        return tuple(range(10))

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

    def solve(self):
        try:
            self._process(0)
        except TimeBudgetExceeded:
            pass
        return self.fit_count, self.first_fit, self.answers, self.answer_info

    def _process(self, idx):
        self._check_deadline()
        if self.fit_count >= self.max_fits:
            return
        if idx == len(self.examples):
            # FIT FOUND - all examples consistent
            self.fit_count += 1
            if self.first_fit is None:
                self.first_fit = (dict(self.mapping), dict(self.op_assign))
            self._compute_query()
            return

        s0, s1, op_sym, s3, s4, rsyms = self.examples[idx]
        rlen = len(rsyms)
        rules_to_try = (
            [self.op_assign[op_sym]] if op_sym in self.op_assign
            else range(NUM_RULES)
        )

        for d0 in self._vals(s0):
            n0 = self._assign(s0, d0)
            if n0 is None:
                continue
            for d1 in self._vals(s1):
                n1 = self._assign(s1, d1)
                if n1 is None:
                    continue
                for d3 in self._vals(s3):
                    n3 = self._assign(s3, d3)
                    if n3 is None:
                        continue
                    for d4 in self._vals(s4):
                        n4 = self._assign(s4, d4)
                        if n4 is None:
                            continue
                        for rule_id in rules_to_try:
                            try:
                                r = RULE_FUNCS[rule_id](d0, d1, d3, d4, op_sym)
                            except Exception:
                                r = None
                            if r is None or len(r) == 0:
                                continue
                            if isinstance(r[0], str):
                                prefix = r[0]
                                digits = r[1:]
                            else:
                                prefix = ""
                                digits = r
                            r_pos = 0
                            if prefix:
                                if not rsyms or rsyms[0] != prefix:
                                    continue
                                r_pos += 1
                            if len(digits) != rlen - r_pos:
                                continue
                            # Verify digits are 0-9
                            bad = False
                            for d in digits:
                                if not isinstance(d, int) or d < 0 or d > 9:
                                    bad = True
                                    break
                            if bad:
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
                            if self.fit_count >= self.max_fits:
                                self._undo(s4, n4)
                                self._undo(s3, n3)
                                self._undo(s1, n1)
                                self._undo(s0, n0)
                                return
                        self._undo(s4, n4)
                    self._undo(s3, n3)
                self._undo(s1, n1)
            self._undo(s0, n0)

    def _compute_query(self):
        qs0, qs1, qop, qs3, qs4 = self.query
        # If any query symbol isn't in mapping, we can't predict — skip.
        for s in (qs0, qs1, qs3, qs4):
            if s not in self.mapping:
                return
        d0 = self.mapping[qs0]; d1 = self.mapping[qs1]
        d3 = self.mapping[qs3]; d4 = self.mapping[qs4]
        rule_cand = (
            [self.op_assign[qop]] if qop in self.op_assign
            else range(NUM_RULES)
        )
        d2s = {}
        for sym, d in self.mapping.items():
            d2s.setdefault(d, sym)

        for rule_id in rule_cand:
            try:
                r = RULE_FUNCS[rule_id](d0, d1, d3, d4, qop)
            except Exception:
                continue
            if r is None or len(r) == 0:
                continue
            if isinstance(r[0], str):
                parts = [r[0]]; digits = r[1:]
            else:
                parts = []; digits = r
            ok = True
            for d in digits:
                if not isinstance(d, int) or d not in d2s:
                    ok = False
                    break
                parts.append(d2s[d])
            if not ok:
                continue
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

    deadline = time.time() + total_budget_s
    solver = Solver(examples, query, unique=True, max_fits=20, deadline=deadline)
    t0 = time.time()
    fit_count, first_fit, answers, answer_info = solver.solve()
    elapsed = time.time() - t0

    if fit_count == 0:
        return {
            "prediction": None,
            "fit_count": 0,
            "mapping": {},
            "op_map": {},
            "strategy": "no-fit",
            "elapsed": elapsed,
            "timed_out": elapsed >= total_budget_s,
        }

    # Pick best query answer if any
    if answers:
        best, _ = answers.most_common(1)[0]
        m, om = answer_info[best]  # om already has rule-name strings
        strategy = "fit-query-pred"
        prediction = best
        op_map_named = dict(om)
    else:
        # Only example-fit, no query prediction
        m, om = first_fit  # om has rule_id integers
        strategy = "fit-example-only"
        prediction = None
        op_map_named = {k: RULE_NAMES[v] for k, v in om.items()}

    return {
        "prediction": prediction,
        "fit_count": fit_count,
        "mapping": {k: m[k] for k in m},
        "op_map": op_map_named,
        "strategy": strategy,
        "elapsed": elapsed,
        "timed_out": elapsed >= total_budget_s,
    }


def solve_one(problem, total_budget_s=30):
    out = solve_problem(problem, total_budget_s=total_budget_s)
    out["id"] = problem["id"]
    out["category"] = problem["category"]
    out["gold"] = problem.get("answer")
    out["model_correct"] = problem.get("model_correct")
    out["model_prediction"] = problem.get("model_prediction")
    out["verified"] = (out.get("prediction") is not None
                       and out.get("prediction") == out.get("gold"))
    return out


def run(input_path, output_path, n_workers, budget_s):
    problems = []
    with open(input_path) as f:
        for line in f:
            problems.append(json.loads(line))
    print(f"V7: {NUM_RULES} rules, {len(problems)} problems, {n_workers} workers, "
          f"{budget_s}s/problem")
    results = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=n_workers) as exe:
        futures = {exe.submit(solve_one, p, budget_s): p["id"]
                   for p in problems}
        done = 0
        for fut in as_completed(futures):
            pid = futures[fut]
            try:
                r = fut.result()
            except Exception as e:
                r = {"id": pid, "error": str(e), "prediction": None,
                     "fit_count": 0, "strategy": "error"}
            results.append(r)
            done += 1
            if done % 25 == 0 or done == len(problems):
                # Incremental write
                results.sort(key=lambda x: x["id"])
                with open(output_path, "w") as f:
                    for r in results:
                        f.write(json.dumps(r) + "\n")
                fits = sum(1 for r in results if r.get("fit_count", 0) > 0)
                verified = sum(1 for r in results if r.get("verified", False))
                elapsed = time.time() - t0
                print(f"  [{done}/{len(problems)}] fits={fits} verified={verified} "
                      f"elapsed={elapsed:.0f}s")
    results.sort(key=lambda x: x["id"])
    with open(output_path, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"\nDone in {time.time()-t0:.1f}s")
    fits = sum(1 for r in results if r.get("fit_count", 0) > 0)
    verified = sum(1 for r in results if r.get("verified", False))
    print(f"Fits: {fits}/{len(results)} ({100*fits/len(results):.1f}%)")
    print(f"Verified (correct prediction): {verified}/{len(results)} ({100*verified/len(results):.1f}%)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="all_cryptarithm.jsonl")
    ap.add_argument("--output", default="solver_v7_predictions.jsonl")
    ap.add_argument("--workers", type=int, default=40)
    ap.add_argument("--budget", type=int, default=30)
    args = ap.parse_args()
    run(args.input, args.output, args.workers, args.budget)
