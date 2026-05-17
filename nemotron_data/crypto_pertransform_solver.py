#!/usr/bin/env python3
"""
Per-operator-transform cryptarithm solver.

Key insight: each OPERATOR CHARACTER can have its own (rev_lv, rev_rv, rev_result)
transform combination. The current solvers all assume a single global transform.

Uses structured problem files directly (no prompt parsing needed).

Also adds more operations: signed subtraction with negative result support.
"""
from __future__ import annotations
import json, time, math
from multiprocessing import Pool, cpu_count
from pathlib import Path
from collections import Counter
from itertools import product as iproduct

PROBLEMS_DIR = Path("/home/kd/Desktop/proj/kaggle/nemotron/dataset/huikang-upstream/problems")
COMBINED = Path("/home/kd/Desktop/proj/kaggle/nemotron_data/final_combined_predictions.jsonl")
OUT = Path("/home/kd/Desktop/proj/kaggle/nemotron_data/crypto_pertransform_results.jsonl")

# ============================================================
# Operations
# ============================================================
def _dw(a: int, b: int, fn) -> int:
    sa, sb = str(a), str(b)
    n = max(len(sa), len(sb))
    sa = sa.zfill(n); sb = sb.zfill(n)
    return int("".join(str(fn(int(x), int(y)) % 10) for x, y in zip(sa, sb)))

OPS = [
    ("add",        lambda a, b: a + b),
    ("abs_diff",   lambda a, b: abs(a - b)),
    ("mul",        lambda a, b: a * b),
    ("concat",     lambda a, b: a * 100 + b),
    ("rev_concat", lambda a, b: b * 100 + a),
    ("sub",        lambda a, b: a - b if a >= b else None),
    ("rev_sub",    lambda a, b: b - a if b >= a else None),
    ("min_op",     lambda a, b: min(a, b)),
    ("max_op",     lambda a, b: max(a, b)),
    ("floordiv",   lambda a, b: a // b if b > 0 else None),
    ("mod",        lambda a, b: a % b if b > 0 else None),
    ("dxor",       lambda a, b: _dw(a, b, lambda x, y: x ^ y)),
    ("dor",        lambda a, b: _dw(a, b, lambda x, y: x | y)),
    ("dand",       lambda a, b: _dw(a, b, lambda x, y: x & y)),
    ("bxor",       lambda a, b: a ^ b),
    ("bor",        lambda a, b: a | b),
    ("band",       lambda a, b: a & b),
]
N_OPS = len(OPS)
OP_NAMES = [n for n, _ in OPS]
OP_FNS = [fn for _, fn in OPS]
OP_PAD4 = [n in ("concat", "rev_concat") for n, _ in OPS]

TRANSFORMS = [
    (False, False, False),
    (False, False, True),
    (False, True,  False),
    (False, True,  True),
    (True,  False, False),
    (True,  False, True),
    (True,  True,  False),
    (True,  True,  True),
]

def rev_int(v: int) -> int:
    return int(str(v)[::-1])

def result_str_compute(op_idx: int, raw: int, rev_res: bool) -> str:
    """Zero-pad for concat ops; string-reverse for rev_result."""
    if OP_PAD4[op_idx]:
        base = str(raw).zfill(4)
    else:
        base = str(raw)
    return base[::-1] if rev_res else base


def _build_feasible():
    """Feasible result lengths per (op_idx, transform_idx)."""
    feasible = [[set() for _ in range(8)] for _ in range(N_OPS)]
    for a in range(100):
        for b in range(100):
            for i, fn in enumerate(OP_FNS):
                for ti, (rl, rr, rres) in enumerate(TRANSFORMS):
                    la = rev_int(a) if rl else a
                    rb = rev_int(b) if rr else b
                    v = fn(la, rb)
                    if v is not None and v >= 0:
                        s = result_str_compute(i, v, rres)
                        feasible[i][ti].add(len(s))
    return [[frozenset(s) for s in row] for row in feasible]

_FEASIBLE = _build_feasible()


# ============================================================
# Per-operator-transform CSP solver
# ============================================================
class PerOpTransformSolver:
    """
    For each operator character, assigns its own (transform_idx, op_idx).
    op_assign maps op_char -> (op_idx, transform_idx).
    """
    def __init__(self, examples, query, gold, time_limit=30.0, bijective=True):
        oracle = (query[0], query[1], query[2], gold)
        self.examples = [oracle] + list(examples)
        self.n = len(self.examples)
        self.time_limit = time_limit
        self.bijective = bijective
        self.t0 = 0.0
        self.found = False

    def solve(self) -> bool:
        self.t0 = time.monotonic()
        self._process(0, {}, set(), {})
        return self.found

    def _timeout(self):
        return time.monotonic() - self.t0 >= self.time_limit

    def _process(self, idx, mapping, used, op_assign):
        if self.found or self._timeout():
            return
        if idx == self.n:
            self.found = True
            return

        lv_str, op_ch, rv_str, res_str = self.examples[idx]
        rlen = len(res_str)

        new_syms = []
        seen = set()
        for s in (*lv_str, *rv_str):
            if s not in mapping and s not in seen:
                new_syms.append(s)
                seen.add(s)

        self._assign_syms(idx, 0, new_syms, lv_str, op_ch, rv_str, res_str,
                          rlen, mapping, used, op_assign)

    def _assign_syms(self, idx, pos, new_syms, lv_str, op_ch, rv_str, res_str,
                     rlen, mapping, used, op_assign):
        if self.found or self._timeout():
            return

        if pos < len(new_syms):
            sym = new_syms[pos]
            for dig in range(10):
                if self.bijective and dig in used:
                    continue
                mapping[sym] = dig
                used.add(dig)
                self._assign_syms(idx, pos + 1, new_syms, lv_str, op_ch,
                                   rv_str, res_str, rlen, mapping, used, op_assign)
                del mapping[sym]
                used.discard(dig)
                if self.found or self._timeout():
                    return
            return

        lv = self._decode(lv_str, mapping)
        rv = self._decode(rv_str, mapping)
        if lv is None or rv is None:
            return

        if op_ch in op_assign:
            # Already assigned: (op_idx, tidx)
            op_idx, tidx = op_assign[op_ch]
            rev_lv, rev_rv, rev_res = TRANSFORMS[tidx]
            lv_t = rev_int(lv) if rev_lv else lv
            rv_t = rev_int(rv) if rev_rv else rv
            if rlen not in _FEASIBLE[op_idx][tidx]:
                return
            raw = OP_FNS[op_idx](lv_t, rv_t)
            if raw is None or raw < 0:
                return
            rd_str = result_str_compute(op_idx, raw, rev_res)
            if len(rd_str) != rlen:
                return
            self._try_result(idx, res_str, rd_str, mapping, used, op_assign, None)
        else:
            # Try all (op_idx, transform_idx) combos for this operator
            for tidx in range(8):
                if self._timeout():
                    return
                rev_lv, rev_rv, rev_res = TRANSFORMS[tidx]
                lv_t = rev_int(lv) if rev_lv else lv
                rv_t = rev_int(rv) if rev_rv else rv
                for op_idx in range(N_OPS):
                    if rlen not in _FEASIBLE[op_idx][tidx]:
                        continue
                    raw = OP_FNS[op_idx](lv_t, rv_t)
                    if raw is None or raw < 0:
                        continue
                    rd_str = result_str_compute(op_idx, raw, rev_res)
                    if len(rd_str) != rlen:
                        continue
                    op_assign[op_ch] = (op_idx, tidx)
                    self._try_result(idx, res_str, rd_str, mapping, used, op_assign, op_ch)
                    if op_ch in op_assign:
                        del op_assign[op_ch]
                    if self.found or self._timeout():
                        return

    def _try_result(self, idx, res_str, rd_str, mapping, used, op_assign, new_op_ch):
        ok = True
        assigns = []
        for rs, rch in zip(res_str, rd_str):
            rdig = int(rch)
            if rs in mapping:
                if mapping[rs] != rdig:
                    ok = False
                    break
                assigns.append((rs, False))
            elif self.bijective and rdig in used:
                ok = False
                break
            else:
                mapping[rs] = rdig
                used.add(rdig)
                assigns.append((rs, True))

        if ok:
            self._process(idx + 1, mapping, used, op_assign)

        for rs, was_new in reversed(assigns):
            if was_new:
                used.discard(mapping[rs])
                del mapping[rs]

    @staticmethod
    def _decode(s, mapping):
        v = 0
        for c in s:
            if c not in mapping:
                return None
            v = v * 10 + mapping[c]
        return v


# ============================================================
# Per-problem solver using structured data
# ============================================================
def solve_problem(record: dict, time_limit: float = 90.0) -> dict:
    cat = record["category"]
    gold = str(record.get("gold", record.get("answer", ""))).strip()
    pid = record["id"]
    result = {"id": pid, "category": cat, "gold": gold,
               "verified": False, "method": "none"}

    if cat not in ("cryptarithm_deduce", "cryptarithm_guess"):
        result["method"] = "wrong_category"
        return result

    # Load structured problem data
    prob_path = PROBLEMS_DIR / f"{pid}.jsonl"
    if not prob_path.exists():
        result["method"] = "no_problem_file"
        return result

    with open(prob_path) as f:
        prob = json.loads(f.read())

    examples = []
    for ex in prob["examples"]:
        iv = ex["input_value"]
        ov = ex["output_value"]
        if len(iv) == 5:
            examples.append((iv[0:2], iv[2], iv[3:5], ov))

    qv = prob["question"]
    if len(qv) != 5:
        result["method"] = "bad_query"
        return result
    query = (qv[0:2], qv[2], qv[3:5])

    if not examples:
        result["method"] = "parse_fail"
        return result

    t_start = time.monotonic()

    # Try bijective first
    remaining = time_limit - (time.monotonic() - t_start)
    tlim = min(remaining * 0.6, 60.0)
    solver = PerOpTransformSolver(examples, query, gold, time_limit=tlim, bijective=True)
    if solver.solve():
        result["verified"] = True
        result["method"] = "bijective_pertransform"
        return result

    # Try non-bijective
    remaining = time_limit - (time.monotonic() - t_start)
    if remaining > 0.5:
        solver2 = PerOpTransformSolver(examples, query, gold, time_limit=remaining * 0.8,
                                        bijective=False)
        if solver2.solve():
            result["verified"] = True
            result["method"] = "nonbijective_pertransform"
            return result

    remaining = time_limit - (time.monotonic() - t_start)
    result["method"] = "timeout" if remaining <= 1.0 else "no_solution"
    return result


def _worker(args):
    record, time_limit = args
    t0 = time.monotonic()
    r = solve_problem(record, time_limit=time_limit)
    r["elapsed"] = round(time.monotonic() - t0, 2)
    return r


def main():
    verified_ids = set()
    if COMBINED.exists():
        for line in COMBINED.open():
            d = json.loads(line)
            if d.get("verified"):
                verified_ids.add(d["id"])

    combined = {}
    with open(COMBINED) as f:
        for line in f:
            d = json.loads(line)
            combined[d["id"]] = d

    problems = []
    for d in combined.values():
        if not d.get("verified") and d["category"] in ("cryptarithm_deduce", "cryptarithm_guess"):
            problems.append(d)

    print(f"Problems: {len(problems)}, Cores: {cpu_count()}", flush=True)

    time_limit = 120.0
    tasks = [(p, time_limit) for p in problems]
    results = []
    n_verified = 0
    n_done = 0
    t_start = time.monotonic()

    with Pool(cpu_count()) as pool:
        for r in pool.imap_unordered(_worker, tasks, chunksize=1):
            results.append(r)
            n_done += 1
            if r["verified"]:
                n_verified += 1
                print(
                    f"[{n_done}/{len(problems)}] VERIFIED {r['id']} "
                    f"method={r['method']} t={r['elapsed']:.1f}s "
                    f"| total={n_verified} elapsed={time.monotonic()-t_start:.0f}s",
                    flush=True,
                )
            elif n_done % 20 == 0:
                print(f"[{n_done}/{len(problems)}] ... verified={n_verified} "
                      f"elapsed={time.monotonic()-t_start:.0f}s", flush=True)

    print(f"\nDone: verified={n_verified}/{len(problems)}", flush=True)
    methods = Counter(r["method"] for r in results)
    print("Methods:", dict(methods.most_common()), flush=True)

    with OUT.open("w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"Written to {OUT}", flush=True)


if __name__ == "__main__":
    main()
