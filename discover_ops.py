"""
Empirically discover correct operation semantics for cryptarithm_deduce problems.

For each verified problem, try to find a (mapping, operation, transform) tuple
that makes all examples AND the gold answer consistent using an extended op set.
"""
from __future__ import annotations

import json
import math
import signal
from collections import Counter
from pathlib import Path

PREDICTIONS = Path("/home/kd/Desktop/proj/kaggle/nemotron_data/final_combined_predictions.jsonl")
PROBLEMS_DIR = Path("/home/kd/Desktop/proj/kaggle/nemotron/dataset/huikang-upstream/problems")

# ---- Extended operation set ----
def _safe(f):
    def g(a, b):
        try:
            r = f(a, b)
            return r
        except Exception:
            return None
    return g

EXTENDED_OPS = [
    # name, func
    ("add",         lambda a, b: a + b),
    ("sub",         lambda a, b: a - b),
    ("abs_diff",    lambda a, b: abs(a - b)),
    ("rev_sub",     lambda a, b: b - a),
    ("mul",         lambda a, b: a * b),
    ("floordiv",    _safe(lambda a, b: a // b if b != 0 else None)),
    ("floordiv_rv", _safe(lambda a, b: b // a if a != 0 else None)),
    ("mod",         _safe(lambda a, b: a % b if b != 0 else None)),
    ("mod_rv",      _safe(lambda a, b: b % a if a != 0 else None)),
    ("concat",      lambda a, b: a * 100 + b),
    ("rev_concat",  lambda a, b: b * 100 + a),
    ("lt",          lambda a, b: 1 if a < b else 0),
    ("gt",          lambda a, b: 1 if a > b else 0),
    ("eq",          lambda a, b: 1 if a == b else 0),
    ("min",         lambda a, b: min(a, b)),
    ("max",         lambda a, b: max(a, b)),
    ("bitand",      lambda a, b: a & b),
    ("bitor",       lambda a, b: a | b),
    ("bitxor",      lambda a, b: a ^ b),
    ("pow",         _safe(lambda a, b: a ** b if 0 <= b <= 3 else None)),
    ("pow_rv",      _safe(lambda a, b: b ** a if 0 <= a <= 3 else None)),
    ("sum_digits",  lambda a, b: (a // 10 + a % 10 + b // 10 + b % 10)),
    ("diff_digits", lambda a, b: abs((a // 10 + a % 10) - (b // 10 + b % 10))),
    ("gcd",         lambda a, b: math.gcd(a, b)),
    ("lcm",         _safe(lambda a, b: (a * b) // math.gcd(a, b) if math.gcd(a, b) != 0 else None)),
]

ORIGINAL_OP_NAMES = {"add", "abs_diff", "mul", "concat", "rev_concat"}


def num_to_digits(n) -> tuple | None:
    """Convert non-negative int to tuple of digits."""
    if n is None or n < 0:
        return None
    if n == 0:
        return (0,)
    d = []
    while n > 0:
        d.append(n % 10)
        n //= 10
    return tuple(reversed(d))


def rev_digits(n) -> int | None:
    if n is None or n < 0:
        return None
    s = str(n)
    return int(s[::-1])


def parse_problem(prob: dict):
    examples = []
    for ex in prob['examples']:
        iv = ex['input_value']
        ov = ex['output_value']
        if len(iv) == 5:
            examples.append((iv[0], iv[1], iv[2], iv[3], iv[4], tuple(ov)))
    qv = prob['question']
    query = (qv[0], qv[1], qv[2], qv[3], qv[4]) if len(qv) == 5 else None
    return examples, query, prob['answer']


# Return codes for _try_assign
ASSIGN_OK_NEW = 1     # new assignment made
ASSIGN_OK_EXISTING = 2  # already assigned to this digit (consistent)
ASSIGN_CONFLICT = 0   # conflict (already assigned to different digit, or digit taken by different sym)


class DiscoverySolver:
    """
    CSP solver (unique=True mode). Tries each (operation, result_reverse) combo
    and finds solutions where the gold answer is produced for the query.
    """

    def __init__(self, examples, query, gold_answer, unique=True):
        self.examples = examples
        self.query = query
        self.gold = tuple(gold_answer)
        self.unique = unique
        self.solutions = []  # list of (op_name, use_rev, mapping_snapshot)
        self.max_sols = 3  # stop after finding a few per (op, rev) combo

    def solve(self):
        for op_name, op_func in EXTENDED_OPS:
            for use_rev in (False, True):
                self.solutions.clear()
                mapping = {}
                used = {}  # digit -> sym (only used when unique=True)
                self._search(0, op_name, op_func, use_rev, mapping, used)
                if self.solutions:
                    return op_name, use_rev, self.solutions[0][2]
        return None, None, None

    def solve_all(self):
        """Return (op_name, use_rev) for all combos that work."""
        results = []
        for op_name, op_func in EXTENDED_OPS:
            for use_rev in (False, True):
                self.solutions.clear()
                mapping = {}
                used = {}
                self._search(0, op_name, op_func, use_rev, mapping, used)
                if self.solutions:
                    results.append((op_name, use_rev))
        return results

    def _search(self, idx, op_name, op_func, use_rev, mapping, used):
        if len(self.solutions) >= self.max_sols:
            return

        if idx == len(self.examples):
            self._check_query(op_name, op_func, use_rev, mapping, used)
            return

        s0, s1, _op_sym, s3, s4, rsyms = self.examples[idx]
        rlen = len(rsyms)

        def vals(sym):
            if sym in mapping:
                return [mapping[sym]]
            if self.unique:
                return [d for d in range(10) if d not in used]
            return list(range(10))

        for d0 in vals(s0):
            st0 = self._assign(s0, d0, mapping, used)
            if st0 == ASSIGN_CONFLICT: continue
            for d1 in vals(s1):
                st1 = self._assign(s1, d1, mapping, used)
                if st1 == ASSIGN_CONFLICT: continue
                lv = d0 * 10 + d1
                for d3 in vals(s3):
                    st3 = self._assign(s3, d3, mapping, used)
                    if st3 == ASSIGN_CONFLICT: continue
                    for d4 in vals(s4):
                        st4 = self._assign(s4, d4, mapping, used)
                        if st4 == ASSIGN_CONFLICT: continue
                        rv = d3 * 10 + d4

                        result_val = op_func(lv, rv)
                        if use_rev:
                            result_val = rev_digits(result_val)
                        rd = num_to_digits(result_val)

                        if rd is not None and len(rd) == rlen:
                            r_assigns = []
                            ok = True
                            for rs, rdig in zip(rsyms, rd):
                                st = self._assign(rs, rdig, mapping, used)
                                if st == ASSIGN_CONFLICT:
                                    ok = False
                                    break
                                r_assigns.append((rs, st))

                            if ok:
                                self._search(idx + 1, op_name, op_func, use_rev, mapping, used)

                            for rs, st in reversed(r_assigns):
                                self._undo(rs, st, mapping, used)

                        self._undo(s4, st4, mapping, used)
                    self._undo(s3, st3, mapping, used)
                self._undo(s1, st1, mapping, used)
            self._undo(s0, st0, mapping, used)

    def _check_query(self, op_name, op_func, use_rev, mapping, used):
        qs0, qs1, _qop, qs3, qs4 = self.query
        for s in (qs0, qs1, qs3, qs4):
            if s not in mapping:
                return

        ql = mapping[qs0] * 10 + mapping[qs1]
        qr = mapping[qs3] * 10 + mapping[qs4]

        result_val = op_func(ql, qr)
        if use_rev:
            result_val = rev_digits(result_val)
        rd = num_to_digits(result_val)
        if rd is None:
            return

        # Build reverse mapping digit -> sym (prefer smallest/first assigned sym)
        d2s = {}
        for s, d in mapping.items():
            if d not in d2s:
                d2s[d] = s

        parts = []
        ok = True
        for d in rd:
            if d not in d2s:
                ok = False
                break
            parts.append(d2s[d])

        if ok and tuple(parts) == self.gold:
            self.solutions.append((op_name, use_rev, dict(mapping)))

    def _assign(self, sym, dig, mapping, used):
        if sym in mapping:
            return ASSIGN_OK_EXISTING if mapping[sym] == dig else ASSIGN_CONFLICT
        if self.unique and dig in used:
            return ASSIGN_CONFLICT
        mapping[sym] = dig
        if self.unique:
            used[dig] = sym
        return ASSIGN_OK_NEW

    def _undo(self, sym, status, mapping, used):
        if status == ASSIGN_OK_NEW:
            dig = mapping.pop(sym)
            if self.unique:
                used.pop(dig, None)


def solve_with_timeout(solver, timeout=5):
    def handler(signum, frame):
        raise TimeoutError()
    old = signal.signal(signal.SIGALRM, handler)
    signal.alarm(timeout)
    result = [None, None, None]
    try:
        op_name, use_rev, mapping = solver.solve()
        result = [op_name, use_rev, mapping]
    except TimeoutError:
        pass
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)
    return result


def solve_all_with_timeout(solver, timeout=5):
    def handler(signum, frame):
        raise TimeoutError()
    old = signal.signal(signal.SIGALRM, handler)
    signal.alarm(timeout)
    results = []
    timed_out = False
    try:
        results = solver.solve_all()
    except TimeoutError:
        timed_out = True
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)
    return results, timed_out


def main():
    # Load verified problems
    verified = []
    with open(PREDICTIONS) as f:
        for line in f:
            r = json.loads(line)
            if r.get('category') == 'cryptarithm_deduce' and r.get('verified') == True:
                verified.append(r)

    print(f"Total verified cryptarithm_deduce problems: {len(verified)}")
    print()

    results = []
    ext_solved = 0
    orig_solved = 0
    ext_nonuniq_solved = 0
    ext_timeout = 0

    op_usage_ext = Counter()
    op_usage_orig = Counter()
    rev_usage = 0
    unsolvable = []

    for i, rec in enumerate(verified):
        pid = rec['id']
        gold = rec['gold']

        prob_path = PROBLEMS_DIR / f"{pid}.jsonl"
        if not prob_path.exists():
            print(f"  [{i+1}] {pid}: problem file not found!")
            continue

        with open(prob_path) as f:
            prob = json.loads(f.read())

        examples, query, answer = parse_problem(prob)

        if not examples or query is None:
            print(f"  [{i+1}] {pid}: parse failed")
            continue

        # --- Extended ops, unique mapping ---
        solver_ext = DiscoverySolver(examples, query, gold, unique=True)
        all_combos, timed_out = solve_all_with_timeout(solver_ext, timeout=5)

        if timed_out:
            ext_timeout += 1

        ext_ok = len(all_combos) > 0
        if ext_ok:
            ext_solved += 1
            found_ops = set(op for op, _ in all_combos)
            found_rev = any(use_rev for _, use_rev in all_combos)
            for op_name in found_ops:
                op_usage_ext[op_name] += 1
            if found_rev:
                rev_usage += 1

            # Check if original ops suffice
            orig_ops = found_ops & ORIGINAL_OP_NAMES
            if orig_ops:
                orig_solved += 1
                for op_name in orig_ops:
                    op_usage_orig[op_name] += 1
        else:
            # Try non-unique mapping
            solver_nu = DiscoverySolver(examples, query, gold, unique=False)
            all_combos_nu, _ = solve_all_with_timeout(solver_nu, timeout=5)
            if all_combos_nu:
                ext_nonuniq_solved += 1
                found_ops_nu = set(op for op, _ in all_combos_nu)
                for op_name in found_ops_nu:
                    op_usage_ext[op_name] += 1  # count these too
            else:
                unsolvable.append(pid)

        result = {
            "id": pid,
            "gold": gold,
            "ext_solved_unique": ext_ok,
            "timeout": timed_out,
            "combos": [(op, rev) for op, rev in all_combos] if all_combos else [],
        }
        results.append(result)

        if (i + 1) % 25 == 0:
            print(f"  [{i+1}/{len(verified)}] ext_unique={ext_solved} orig_within={orig_solved} nonuniq={ext_nonuniq_solved} timeout={ext_timeout} unsolvable={len(unsolvable)}")

    # Summary
    n = len(results)
    print(f"\n{'='*60}")
    print(f"SUMMARY: {n} problems analyzed")
    print(f"Unique-mapping solvable (extended ops): {ext_solved}/{n} = {100*ext_solved/n:.1f}%")
    print(f"  Of those, solvable with original 5 ops: {orig_solved}/{n} = {100*orig_solved/n:.1f}%")
    print(f"Non-unique mapping solvable (extended ops, after unique fails): {ext_nonuniq_solved}")
    total_solved = ext_solved + ext_nonuniq_solved
    print(f"Total solvable (unique OR non-unique): {total_solved}/{n} = {100*total_solved/n:.1f}%")
    print(f"Extended timeout: {ext_timeout}")
    print(f"Truly unsolvable: {len(unsolvable)}")
    print(f"Problems using result-reverse: {rev_usage}")

    print(f"\nOp usage in unique-mapping solutions (problems solved by each op):")
    for op_name, count in op_usage_ext.most_common():
        in_orig = " [ORIGINAL]" if op_name in ORIGINAL_OP_NAMES else " [NEW]"
        print(f"  {op_name:20s}: {count:3d}/{n} ({100*count/n:.1f}%){in_orig}")

    if unsolvable:
        print(f"\nTruly unsolvable IDs ({len(unsolvable)}):")
        for pid in unsolvable[:20]:
            print(f"  {pid}")

        print(f"\n--- Sample unsolvable problem ---")
        for pid in unsolvable[:3]:
            prob_path = PROBLEMS_DIR / f"{pid}.jsonl"
            with open(prob_path) as f:
                prob = json.loads(f.read())
            examples, query, answer = parse_problem(prob)
            print(f"\nID: {pid}")
            print(f"Gold answer: {answer}")
            print(f"Query: {''.join(query)}")
            for ex in examples:
                s0,s1,op,s3,s4,rsyms = ex
                lhs = s0+s1+op+s3+s4
                rhs = ''.join(rsyms)
                print(f"  {lhs} = {rhs}")

    # Save results
    out_path = Path("/home/kd/Desktop/proj/kaggle/nemotron/discover_ops_results.jsonl")
    with open(out_path, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
