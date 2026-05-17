#!/usr/bin/env python3
"""
Fixed cryptarithm solver:
1. Concat/rev_concat always produce 4-char zero-padded results
2. Added bitwise XOR/OR/AND operations (integer-level, not digit-wise)
3. Universal parser: position 2 is always the operator for 5-char LHS
4. All 8 operand/result transform combinations
"""
from __future__ import annotations
import json, re, time
from multiprocessing import Pool, cpu_count
from pathlib import Path
from collections import Counter

FAILED = Path("/home/kd/Desktop/proj/kaggle/nemotron_data/failed_predictions.jsonl")
COMBINED = Path("/home/kd/Desktop/proj/kaggle/nemotron_data/final_combined_predictions.jsonl")
OUT = Path("/home/kd/Desktop/proj/kaggle/nemotron_data/crypto_fixed_results.jsonl")

# ============================================================
# Operations
# ============================================================
def _dw(a: int, b: int, fn) -> int:
    sa, sb = str(a), str(b)
    n = max(len(sa), len(sb))
    sa = sa.zfill(n); sb = sb.zfill(n)
    return int("".join(str(fn(int(x), int(y)) % 10) for x, y in zip(sa, sb)))

def _safe(v):
    return None if (v is None or v < 0 or not isinstance(v, int)) else v

# Special sentinel for 4-digit padded result ops
_PAD4 = True

OPS = [
    ("add",        lambda a, b: a + b,           False),
    ("abs_diff",   lambda a, b: abs(a - b),       False),
    ("mul",        lambda a, b: a * b,             False),
    ("concat",     lambda a, b: a * 100 + b,       True),   # always 4 digits padded
    ("rev_concat", lambda a, b: b * 100 + a,       True),   # always 4 digits padded
    ("sub",        lambda a, b: _safe(a - b),      False),
    ("rev_sub",    lambda a, b: _safe(b - a),      False),
    ("min_op",     lambda a, b: min(a, b),          False),
    ("max_op",     lambda a, b: max(a, b),          False),
    ("floordiv",   lambda a, b: a // b if b > 0 else None, False),
    ("mod",        lambda a, b: a % b if b > 0 else None, False),
    ("dxor",       lambda a, b: _dw(a, b, lambda x, y: x ^ y), False),
    ("dor",        lambda a, b: _dw(a, b, lambda x, y: x | y), False),
    ("dand",       lambda a, b: _dw(a, b, lambda x, y: x & y), False),
    # Bitwise integer operations (not digit-wise)
    ("bxor",       lambda a, b: a ^ b,            False),
    ("bor",        lambda a, b: a | b,             False),
    ("band",       lambda a, b: a & b,             False),
]
N_OPS = len(OPS)
OP_FNS = [fn for _, fn, _ in OPS]
OP_PAD4 = [pad for _, _, pad in OPS]

def rev_digits(v: int) -> int:
    return int(str(v)[::-1])

def result_str(op_idx: int, raw: int, rev_res: bool) -> str:
    """Get result string, applying zero-padding for concat ops."""
    if rev_res:
        val = rev_digits(raw)
    else:
        val = raw
    if OP_PAD4[op_idx]:
        return str(val).zfill(4)
    return str(val)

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

def _build_feasible():
    """Feasible result lengths per (op, transform_idx)."""
    feasible = [[set() for _ in range(8)] for _ in range(N_OPS)]
    for a in range(100):
        for b in range(100):
            for i, (_, fn, pad4) in enumerate(OPS):
                for ti, (rl, rr, rres) in enumerate(TRANSFORMS):
                    la = rev_digits(a) if rl else a
                    rb = rev_digits(b) if rr else b
                    v = fn(la, rb)
                    if v is not None and v >= 0:
                        s = result_str(i, v, rres)
                        feasible[i][ti].add(len(s))
    return [[frozenset(s) for s in row] for row in feasible]

_FEASIBLE = _build_feasible()

# ============================================================
# Parser: position 2 always operator for 5-char LHS
# ============================================================
def parse_problem(prompt: str):
    examples = []
    query = None
    for line in prompt.strip().split("\n"):
        line = line.strip()
        if not line:
            continue
        if "determine" in line.lower():
            m = re.search(r"for:\s*(.+)", line)
            if m:
                q = m.group(1).strip()
                if len(q) == 5:
                    query = (q[0:2], q[2], q[3:5])
            continue
        if any(kw in line.lower() for kw in ("alice", "rules", "examples", "wonderland", "the")):
            continue
        m = re.match(r"^(.+?)\s*=\s*(.+?)\s*$", line)
        if m:
            lhs = m.group(1).strip()
            rhs = m.group(2).strip()
            if len(lhs) == 5:
                examples.append((lhs[0:2], lhs[2], lhs[3:5], rhs))
    return examples, query

# ============================================================
# CSP Solver
# ============================================================
class Solver:
    def __init__(self, examples, query, gold, time_limit=30.0,
                 bijective=True, transform_idx=0):
        oracle = (query[0], query[1], query[2], gold)
        self.examples = [oracle] + list(examples)
        self.n = len(self.examples)
        self.time_limit = time_limit
        self.bijective = bijective
        self.transform = TRANSFORMS[transform_idx]
        self.tidx = transform_idx
        self.t0 = 0.0
        self.found = False

    def solve(self) -> bool:
        self.t0 = time.monotonic()
        self._process(0, {}, set(), {})
        return self.found

    def _timeout(self) -> bool:
        return time.monotonic() - self.t0 >= self.time_limit

    def _process(self, idx, mapping, used, op_assign):
        if self.found or self._timeout():
            return
        if idx == self.n:
            self.found = True
            return

        lv_str, op_ch, rv_str, res_str = self.examples[idx]
        rlen = len(res_str)
        rev_lv, rev_rv, rev_res = self.transform

        new_syms = []
        seen = set()
        for s in (*lv_str, *rv_str):
            if s not in mapping and s not in seen:
                new_syms.append(s)
                seen.add(s)

        self._assign_syms(idx, 0, new_syms, lv_str, op_ch, rv_str, res_str,
                          rlen, rev_lv, rev_rv, rev_res, mapping, used, op_assign)

    def _assign_syms(self, idx, pos, new_syms, lv_str, op_ch, rv_str, res_str,
                     rlen, rev_lv, rev_rv, rev_res, mapping, used, op_assign):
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
                                   rv_str, res_str, rlen, rev_lv, rev_rv, rev_res,
                                   mapping, used, op_assign)
                del mapping[sym]
                used.discard(dig)
                if self.found or self._timeout():
                    return
            return

        lv = self._decode(lv_str, mapping)
        rv = self._decode(rv_str, mapping)
        if lv is None or rv is None:
            return

        lv_t = rev_digits(lv) if rev_lv else lv
        rv_t = rev_digits(rv) if rev_rv else rv

        if op_ch in op_assign:
            ops_try = [op_assign[op_ch]]
        else:
            ops_try = [
                i for i in range(N_OPS)
                if rlen in _FEASIBLE[i][self.tidx]
            ]

        for op_idx in ops_try:
            if self._timeout():
                return
            raw = OP_FNS[op_idx](lv_t, rv_t)
            if raw is None or raw < 0:
                continue

            rd_str = result_str(op_idx, raw, rev_res)
            if len(rd_str) != rlen:
                continue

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
                op_new = op_ch not in op_assign
                if op_new:
                    op_assign[op_ch] = op_idx
                self._process(idx + 1, mapping, used, op_assign)
                if op_new:
                    del op_assign[op_ch]

            for rs, was_new in reversed(assigns):
                if was_new:
                    used.discard(mapping[rs])
                    del mapping[rs]

            if self.found or self._timeout():
                return

    @staticmethod
    def _decode(s, mapping):
        v = 0
        for c in s:
            if c not in mapping:
                return None
            v = v * 10 + mapping[c]
        return v


# ============================================================
# Per-problem solver
# ============================================================
def solve_problem(record: dict, time_limit: float = 50.0) -> dict:
    cat = record["category"]
    gold = str(record["answer"]).strip()
    result = {
        "id": record["id"],
        "category": cat,
        "gold": gold,
        "verified": False,
        "method": "none",
    }

    if cat not in ("cryptarithm_deduce", "cryptarithm_guess"):
        result["method"] = "wrong_category"
        return result

    examples, query = parse_problem(record["prompt"])
    if not examples or query is None:
        result["method"] = "parse_fail"
        return result

    n_transforms = len(TRANSFORMS)
    t_start = time.monotonic()
    time_per = time_limit / (n_transforms * 2)

    for tidx in range(n_transforms):
        if time.monotonic() - t_start >= time_limit:
            result["method"] = "timeout"
            return result

        remaining = time_limit - (time.monotonic() - t_start)
        tlim = min(time_per * 1.5, remaining * 0.45)
        if tlim <= 0.3:
            break

        solver = Solver(examples, query, gold, time_limit=tlim,
                        bijective=True, transform_idx=tidx)
        if solver.solve():
            result["verified"] = True
            result["method"] = f"bijective_t{tidx}"
            return result

        remaining = time_limit - (time.monotonic() - t_start)
        tlim2 = min(time_per, remaining * 0.3)
        if tlim2 <= 0.2:
            continue
        solver2 = Solver(examples, query, gold, time_limit=tlim2,
                         bijective=False, transform_idx=tidx)
        if solver2.solve():
            result["verified"] = True
            result["method"] = f"nonbijective_t{tidx}"
            return result

    remaining = time_limit - (time.monotonic() - t_start)
    result["method"] = "timeout" if remaining <= 1.0 else "no_solution"
    return result


def _worker(record_and_limit):
    record, time_limit = record_and_limit
    t0 = time.monotonic()
    r = solve_problem(record, time_limit=time_limit)
    r["elapsed"] = round(time.monotonic() - t0, 2)
    return r


def main():
    verified_ids: set[str] = set()
    if COMBINED.exists():
        for line in COMBINED.open():
            d = json.loads(line)
            if d.get("verified"):
                verified_ids.add(d["id"])

    problems = []
    for line in FAILED.open():
        d = json.loads(line)
        if d["category"] in ("cryptarithm_deduce", "cryptarithm_guess"):
            if d["id"] not in verified_ids:
                problems.append(d)

    print(f"Problems to solve: {len(problems)}", flush=True)
    print(f"Using {cpu_count()} CPU cores, {N_OPS} operations, 8 transforms", flush=True)

    time_limit = 60.0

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
                elapsed_total = time.monotonic() - t_start
                print(
                    f"[{n_done}/{len(problems)}] VERIFIED {r['id']} "
                    f"method={r['method']} t={r['elapsed']:.1f}s "
                    f"| total_verified={n_verified} elapsed={elapsed_total:.0f}s",
                    flush=True,
                )
            elif n_done % 50 == 0:
                print(
                    f"[{n_done}/{len(problems)}] ... verified={n_verified} "
                    f"elapsed={time.monotonic()-t_start:.0f}s",
                    flush=True,
                )

    print(f"\nDone: verified={n_verified}/{len(problems)}", flush=True)
    methods = Counter(r["method"] for r in results)
    print("Methods:", dict(methods.most_common()), flush=True)

    with OUT.open("w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"Written to {OUT}", flush=True)


if __name__ == "__main__":
    main()
