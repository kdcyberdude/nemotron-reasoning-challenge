#!/usr/bin/env python3
"""
Parallel oracle solver for cryptarithm_deduce + cryptarithm_guess.

Strategy:
- Oracle mode: add (query, gold) as extra example placed FIRST for max early pruning
- Extended op set: 14 operations + optional result-reverse transform
- Bijective digit mapping: each symbol -> unique digit (injective, subset of 0-9)
- Parallel: multiprocessing.Pool across all CPU cores
- Multiple passes: bijective strict -> non-bijective relaxed

Parse rules:
  deduce: op is ALWAYS at position 2 of 5-char LHS (any char)
  guess:  op is OP_CHARS char at balanced-split position
"""
from __future__ import annotations
import json, re, time, os, sys
from multiprocessing import Pool, cpu_count
from pathlib import Path
from collections import Counter

# ============================================================
# Paths
# ============================================================
FAILED = Path("/home/kd/Desktop/proj/kaggle/nemotron_data/failed_predictions.jsonl")
COMBINED = Path("/home/kd/Desktop/proj/kaggle/nemotron_data/final_combined_predictions.jsonl")
OUT = Path("/home/kd/Desktop/proj/kaggle/nemotron_data/crypto_parallel_oracle_results.jsonl")

# ============================================================
# Operations
# ============================================================
def _dw(a: int, b: int, fn) -> int:
    """Digit-wise op: align, apply fn per digit pair mod 10."""
    sa, sb = str(a), str(b)
    n = max(len(sa), len(sb))
    sa = sa.zfill(n); sb = sb.zfill(n)
    return int("".join(str(fn(int(x), int(y)) % 10) for x, y in zip(sa, sb)))

def _safe(v):
    """Return None if v is negative or non-integer."""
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

# Precompute: for each op, which result lengths are possible (operands 0-99)?
def _build_feasible():
    nrm = [set() for _ in range(N_OPS)]
    rev = [set() for _ in range(N_OPS)]
    for a in range(100):
        for b in range(100):
            for i, fn in enumerate(OP_FNS):
                v = fn(a, b)
                if v is not None and v >= 0:
                    nrm[i].add(len(str(v)))
                    rev[i].add(len(str(rev_digits(v))))
    return [frozenset(s) for s in nrm], [frozenset(s) for s in rev]

_FEASIBLE_NRM, _FEASIBLE_REV = _build_feasible()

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
    """deduce: op always at position 2 of 5-char LHS."""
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
    """Find op position via OP_CHARS balanced-split."""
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
    """guess: OP_CHARS balanced-split."""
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
        query = parsed  # (lv_str, op_char, rv_str) or None
    return examples, query

# ============================================================
# CSP Solver
# ============================================================
class Solver:
    """
    Backtracking CSP solver with:
    - Oracle example first (strong early pruning)
    - Extended op set (N_OPS operations)
    - Optional result-reverse transform (global per puzzle)
    - Injective digit mapping (bijective within used symbols)
    """

    def __init__(self, examples, query, gold, time_limit: float = 25.0,
                 bijective: bool = True):
        oracle = (query[0], query[1], query[2], gold)
        self.examples = [oracle] + list(examples)
        self.n = len(self.examples)
        self.time_limit = time_limit
        self.bijective = bijective
        self.t0 = 0.0
        self.found = False

    def solve(self) -> bool:
        self.t0 = time.monotonic()
        mapping: dict[str, int] = {}
        used: set[int] = set()
        op_assign: dict[str, int] = {}
        # Try without result-reverse first (faster), then with
        for use_rev in (False, True):
            self._process(0, use_rev, mapping, used, op_assign)
            if self.found:
                return True
            if time.monotonic() - self.t0 >= self.time_limit:
                break
        return False

    def _timeout(self) -> bool:
        return time.monotonic() - self.t0 >= self.time_limit

    def _process(self, idx: int, use_rev: bool,
                 mapping: dict, used: set, op_assign: dict):
        if self.found or self._timeout():
            return
        if idx == self.n:
            self.found = True
            return

        lv_str, op_ch, rv_str, res_str = self.examples[idx]
        rlen = len(res_str)
        # (feasible_set unused here; filtering is done per-op below)

        # Collect new (unassigned) symbols from operands in appearance order
        new_syms: list[str] = []
        seen: set[str] = set()
        for s in (*lv_str, *rv_str):
            if s not in mapping and s not in seen:
                new_syms.append(s)
                seen.add(s)

        self._assign_syms(idx, 0, new_syms, lv_str, op_ch, rv_str, res_str,
                          rlen, use_rev, mapping, used, op_assign)

    def _assign_syms(self, idx: int, pos: int, new_syms: list,
                     lv_str: str, op_ch: str, rv_str: str, res_str: str,
                     rlen: int, use_rev: bool,
                     mapping: dict, used: set, op_assign: dict):
        if self.found or self._timeout():
            return

        if pos < len(new_syms):
            sym = new_syms[pos]
            lo, hi = 0, 10
            for dig in range(lo, hi):
                if self.bijective and dig in used:
                    continue
                mapping[sym] = dig
                used.add(dig)
                self._assign_syms(idx, pos + 1, new_syms, lv_str, op_ch,
                                   rv_str, res_str, rlen, use_rev,
                                   mapping, used, op_assign)
                del mapping[sym]
                used.discard(dig)
                if self.found or self._timeout():
                    return
            return

        # All operand symbols assigned; decode operands
        lv = self._decode(lv_str, mapping)
        rv = self._decode(rv_str, mapping)
        if lv is None or rv is None:
            return  # symbol not yet assigned (shouldn't happen here)

        # Determine which ops to try
        if op_ch in op_assign:
            ops_try = [op_assign[op_ch]]
        else:
            # Filter by feasible result lengths
            ops_try = [
                i for i in range(N_OPS)
                if rlen in (_FEASIBLE_REV[i] if use_rev else _FEASIBLE_NRM[i])
            ]

        for op_idx in ops_try:
            if self._timeout():
                return
            raw = OP_FNS[op_idx](lv, rv)
            if raw is None or raw < 0:
                continue
            result_val = rev_digits(raw) if use_rev else raw
            rd_str = str(result_val)
            if len(rd_str) != rlen:
                continue

            # Try to assign result symbols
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
                self._process(idx + 1, use_rev, mapping, used, op_assign)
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
# Per-problem solver entry point
# ============================================================
def solve_problem(record: dict, time_limit: float = 25.0) -> dict:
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

    # Pass 1: bijective
    solver = Solver(examples, query, gold, time_limit=time_limit * 0.7, bijective=True)
    found = solver.solve()
    if found:
        result["verified"] = True
        result["method"] = "bijective_oracle"
        return result
    if not solver.found and solver._timeout():
        result["method"] = "timeout_bijective"
        # Don't give up: try non-bijective with remaining time
        # (will fall through to pass 2 below)

    remaining = time_limit - (time.monotonic() - solver.t0)
    if remaining <= 1.0:
        result["method"] = "timeout_bijective"
        return result

    # Pass 2: non-bijective (allow symbols to share digit values)
    solver2 = Solver(examples, query, gold, time_limit=remaining, bijective=False)
    found2 = solver2.solve()
    if found2:
        result["verified"] = True
        result["method"] = "nonbijective_oracle"
    elif solver2._timeout():
        result["method"] = "timeout"
    else:
        result["method"] = "no_solution"

    return result

# ============================================================
# Worker for multiprocessing
# ============================================================
def _worker(record_and_limit):
    record, time_limit = record_and_limit
    t0 = time.monotonic()
    r = solve_problem(record, time_limit=time_limit)
    r["elapsed"] = round(time.monotonic() - t0, 2)
    return r

# ============================================================
# Main
# ============================================================
def main():
    # Load already-verified IDs from combined file
    verified_ids: set[str] = set()
    if COMBINED.exists():
        for line in COMBINED.open():
            d = json.loads(line)
            if d.get("verified"):
                verified_ids.add(d["id"])

    # Load unverified cryptarithm problems
    problems = []
    for line in FAILED.open():
        d = json.loads(line)
        if d["category"] in ("cryptarithm_deduce", "cryptarithm_guess"):
            if d["id"] not in verified_ids:
                problems.append(d)

    print(f"Problems to solve: {len(problems)}", flush=True)
    print(f"Using {cpu_count()} CPU cores", flush=True)

    time_limit = 28.0  # seconds per problem

    n_cores = cpu_count()
    tasks = [(p, time_limit) for p in problems]

    results = []
    n_verified = 0
    n_done = 0
    t_start = time.monotonic()

    with Pool(n_cores) as pool:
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

    # Summary by method
    methods = Counter(r["method"] for r in results)
    print("Methods:", dict(methods.most_common()), flush=True)

    # Write output
    with OUT.open("w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"Written to {OUT}", flush=True)


if __name__ == "__main__":
    main()
