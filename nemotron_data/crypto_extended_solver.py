#!/usr/bin/env python3
"""
Extended cryptarithm solver: tries all 8 operand/result transform combinations.

Transforms applied PER-PUZZLE (globally consistent):
  rev_lv     : reverse digits of left operand before op
  rev_rv     : reverse digits of right operand before op
  rev_result : reverse digits of result after op

8 combinations = {False,True}^3 for (rev_lv, rev_rv, rev_result)

This extends the parallel oracle solver to handle cases where the puzzle
uses operand-reversal transforms (found in investigation files).
"""
from __future__ import annotations
import json, re, time, os, sys
from multiprocessing import Pool, cpu_count
from pathlib import Path
from collections import Counter

FAILED = Path("/home/kd/Desktop/proj/kaggle/nemotron_data/failed_predictions.jsonl")
COMBINED = Path("/home/kd/Desktop/proj/kaggle/nemotron_data/final_combined_predictions.jsonl")
OUT = Path("/home/kd/Desktop/proj/kaggle/nemotron_data/crypto_extended_results.jsonl")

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

OPS = [
    ("add",        lambda a, b: a + b),
    ("abs_diff",   lambda a, b: abs(a - b)),
    ("mul",        lambda a, b: a * b),
    ("concat",     lambda a, b: a * 100 + b),
    ("rev_concat", lambda a, b: b * 100 + a),
    ("sub",        lambda a, b: _safe(a - b)),
    ("rev_sub",    lambda a, b: _safe(b - a)),
    ("min_op",     lambda a, b: min(a, b)),
    ("max_op",     lambda a, b: max(a, b)),
    ("floordiv",   lambda a, b: a // b if b > 0 else None),
    ("mod",        lambda a, b: a % b if b > 0 else None),
    ("dxor",       lambda a, b: _dw(a, b, lambda x, y: x ^ y)),
    ("dor",        lambda a, b: _dw(a, b, lambda x, y: x | y)),
    ("dand",       lambda a, b: _dw(a, b, lambda x, y: x & y)),
]
N_OPS = len(OPS)
OP_FNS = [fn for _, fn in OPS]

def rev_digits(v: int) -> int:
    return int(str(v)[::-1])

# All 8 transform combos: (rev_lv, rev_rv, rev_result)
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
    """For each op x transform, which result lengths are possible (operands 0-99)?"""
    # 14 ops x 8 transforms -> feasible result lengths
    feasible = [[set() for _ in range(8)] for _ in range(N_OPS)]
    for a in range(100):
        for b in range(100):
            for i, fn in enumerate(OP_FNS):
                for ti, (rl, rr, rres) in enumerate(TRANSFORMS):
                    la = rev_digits(a) if rl else a
                    rb = rev_digits(b) if rr else b
                    v = fn(la, rb)
                    if v is not None and v >= 0:
                        rv2 = rev_digits(v) if rres else v
                        feasible[i][ti].add(len(str(rv2)))
    return [[frozenset(s) for s in row] for row in feasible]

_FEASIBLE = _build_feasible()

# ============================================================
# Parsers
# ============================================================
OP_CHARS = set("+-*/%|&^<>")
_SKIP_KW = frozenset(("alice", "rules", "examples", "wonderland", "the"))

def _skip_line(line: str) -> bool:
    ll = line.lower()
    return any(kw in ll for kw in _SKIP_KW)

def _parse_example_line(line: str):
    m = re.match(r"^(.+?)\s*=\s*(.+?)\s*$", line)
    if not m:
        return None
    return m.group(1).strip(), m.group(2).strip()

def parse_deduce(prompt: str):
    examples, query = [], None
    for line in prompt.strip().split("\n"):
        line = line.strip()
        if not line:
            continue
        if "determine" in line.lower():
            m = re.search(r"for:\s*(.+)", line)
            if m:
                query = m.group(1).strip()
            continue
        if _skip_line(line):
            continue
        pair = _parse_example_line(line)
        if pair:
            lhs, rhs = pair
            if len(lhs) == 5:
                examples.append((lhs[0:2], lhs[2], lhs[3:5], rhs))
    if query and len(query) == 5:
        query = (query[0:2], query[2], query[3:5])
    else:
        query = None
    return examples, query

def _balanced_split(lhs: str):
    cands = [(i, c) for i, c in enumerate(lhs) if c in OP_CHARS]
    balanced = [(i, c) for i, c in cands
                if i > 0 and i < len(lhs) - 1 and len(lhs[:i]) == len(lhs[i+1:])]
    if balanced:
        i, op = balanced[0]
    elif cands:
        i, op = cands[len(cands) // 2]
    else:
        return None
    return lhs[:i], lhs[i], lhs[i + 1:]

def parse_guess(prompt: str):
    examples, query = [], None
    for line in prompt.strip().split("\n"):
        line = line.strip()
        if not line:
            continue
        if "determine" in line.lower():
            m = re.search(r"for:\s*(.+)", line)
            if m:
                query = m.group(1).strip()
            continue
        if _skip_line(line):
            continue
        pair = _parse_example_line(line)
        if pair:
            lhs, rhs = pair
            parsed = _balanced_split(lhs)
            if parsed:
                lv, op, rv = parsed
                examples.append((lv, op, rv, rhs))
    if query:
        parsed = _balanced_split(query)
        query = parsed
    return examples, query

# ============================================================
# CSP Solver
# ============================================================
class Solver:
    def __init__(self, examples, query, gold, time_limit: float = 25.0,
                 bijective: bool = True, transform_idx: int = 0):
        oracle = (query[0], query[1], query[2], gold)
        self.examples = [oracle] + list(examples)
        self.n = len(self.examples)
        self.time_limit = time_limit
        self.bijective = bijective
        self.transform = TRANSFORMS[transform_idx]
        self.t0 = 0.0
        self.found = False
        self.feasible = _FEASIBLE  # [op_idx][transform_idx]
        self.tidx = transform_idx

    def solve(self) -> bool:
        self.t0 = time.monotonic()
        mapping: dict[str, int] = {}
        used: set[int] = set()
        op_assign: dict[str, int] = {}
        self._process(0, mapping, used, op_assign)
        return self.found

    def _timeout(self) -> bool:
        return time.monotonic() - self.t0 >= self.time_limit

    def _process(self, idx: int, mapping: dict, used: set, op_assign: dict):
        if self.found or self._timeout():
            return
        if idx == self.n:
            self.found = True
            return

        lv_str, op_ch, rv_str, res_str = self.examples[idx]
        rlen = len(res_str)
        rev_lv, rev_rv, rev_res = self.transform

        new_syms: list[str] = []
        seen: set[str] = set()
        for s in (*lv_str, *rv_str):
            if s not in mapping and s not in seen:
                new_syms.append(s)
                seen.add(s)

        self._assign_syms(idx, 0, new_syms, lv_str, op_ch, rv_str, res_str,
                          rlen, rev_lv, rev_rv, rev_res, mapping, used, op_assign)

    def _assign_syms(self, idx: int, pos: int, new_syms: list,
                     lv_str: str, op_ch: str, rv_str: str, res_str: str,
                     rlen: int, rev_lv: bool, rev_rv: bool, rev_res: bool,
                     mapping: dict, used: set, op_assign: dict):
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

        # Apply operand transforms
        lv_t = rev_digits(lv) if rev_lv else lv
        rv_t = rev_digits(rv) if rev_rv else rv

        if op_ch in op_assign:
            ops_try = [op_assign[op_ch]]
        else:
            ops_try = [
                i for i in range(N_OPS)
                if rlen in self.feasible[i][self.tidx]
            ]

        for op_idx in ops_try:
            if self._timeout():
                return
            raw = OP_FNS[op_idx](lv_t, rv_t)
            if raw is None or raw < 0:
                continue
            result_val = rev_digits(raw) if rev_res else raw
            rd_str = str(result_val)
            if len(rd_str) != rlen:
                continue

            ok = True
            assigns: list[tuple[str, bool]] = []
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
    def _decode(s: str, mapping: dict) -> int | None:
        v = 0
        for c in s:
            if c not in mapping:
                return None
            v = v * 10 + mapping[c]
        return v


# ============================================================
# Per-problem solver
# ============================================================
def solve_problem(record: dict, time_limit: float = 30.0) -> dict:
    cat = record["category"]
    gold = str(record["answer"]).strip()
    result = {
        "id": record["id"],
        "category": cat,
        "gold": gold,
        "verified": False,
        "method": "none",
    }

    if cat == "cryptarithm_deduce":
        examples, query = parse_deduce(record["prompt"])
    elif cat == "cryptarithm_guess":
        examples, query = parse_guess(record["prompt"])
    else:
        result["method"] = "wrong_category"
        return result

    if not examples or query is None:
        result["method"] = "parse_fail"
        return result

    n_transforms = len(TRANSFORMS)
    time_per = time_limit / (n_transforms * 2)  # 8 transforms x 2 (bij/nonbij)

    t_start = time.monotonic()
    for tidx in range(n_transforms):
        if time.monotonic() - t_start >= time_limit:
            result["method"] = "timeout"
            return result

        # Pass 1: bijective
        remaining = time_limit - (time.monotonic() - t_start)
        tlim = min(time_per * 1.5, remaining * 0.5)
        if tlim <= 0.5:
            break
        solver = Solver(examples, query, gold, time_limit=tlim,
                        bijective=True, transform_idx=tidx)
        if solver.solve():
            result["verified"] = True
            result["method"] = f"bijective_t{tidx}"
            return result

        # Pass 2: non-bijective
        remaining = time_limit - (time.monotonic() - t_start)
        tlim2 = min(time_per, remaining * 0.3)
        if tlim2 <= 0.3:
            continue
        solver2 = Solver(examples, query, gold, time_limit=tlim2,
                         bijective=False, transform_idx=tidx)
        if solver2.solve():
            result["verified"] = True
            result["method"] = f"nonbijective_t{tidx}"
            return result

    remaining = time_limit - (time.monotonic() - t_start)
    if remaining <= 1.0:
        result["method"] = "timeout"
    else:
        result["method"] = "no_solution"

    return result


def _worker(record_and_limit):
    record, time_limit = record_and_limit
    t0 = time.monotonic()
    r = solve_problem(record, time_limit=time_limit)
    r["elapsed"] = round(time.monotonic() - t0, 2)
    return r


def main():
    # Load already-verified IDs
    verified_ids: set[str] = set()
    if COMBINED.exists():
        for line in COMBINED.open():
            d = json.loads(line)
            if d.get("verified"):
                verified_ids.add(d["id"])

    # Also skip problems already solved by crypto_parallel_oracle
    prev_out = Path("/home/kd/Desktop/proj/kaggle/nemotron_data/crypto_parallel_oracle_results.jsonl")
    prev_solved: set[str] = set()
    if prev_out.exists():
        for line in prev_out.open():
            r = json.loads(line)
            if r.get("verified"):
                prev_solved.add(r["id"])

    # Load only no_solution and timeout problems from previous run
    no_sol_ids: set[str] = set()
    if prev_out.exists():
        for line in prev_out.open():
            r = json.loads(line)
            if r["method"] in ("no_solution", "timeout", "parse_fail"):
                no_sol_ids.add(r["id"])

    # Load unverified cryptarithm problems from failed_predictions
    problems = []
    for line in FAILED.open():
        d = json.loads(line)
        if d["category"] in ("cryptarithm_deduce", "cryptarithm_guess"):
            if d["id"] not in verified_ids and d["id"] not in prev_solved:
                # If we have previous results, only retry no_solution/timeout
                if no_sol_ids and d["id"] not in no_sol_ids:
                    continue
                problems.append(d)

    print(f"Problems to solve: {len(problems)}", flush=True)
    print(f"Using {cpu_count()} CPU cores", flush=True)
    print(f"Trying {len(TRANSFORMS)} transform combinations", flush=True)

    time_limit = 45.0  # more time per problem since we try 8 transforms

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
                elapsed_total = time.monotonic() - t_start
                print(
                    f"[{n_done}/{len(problems)}] ... verified={n_verified} "
                    f"elapsed={elapsed_total:.0f}s",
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
