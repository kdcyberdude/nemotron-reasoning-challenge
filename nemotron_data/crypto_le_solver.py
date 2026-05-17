#!/usr/bin/env python3
"""
Extended cryptarithm solver with new encoding modes:
  1. Little-endian (LE) decode: first char = units digit, not tens
  2. Per-operator result offsets: result = op(lv,rv) + offset (offset in {-3..3})
  3. Sum-of-values (SOV): value(s) = Σ val(char), not positional
  4. Outer product (OP): result = concat of T[a][b] for all (a,b) pairs

Builds on the oracle-mode CSP: gold answer is added as first example.
Targets: 221 unsolved cryptarithm_deduce + cryptarithm_guess gold-only problems.
"""
from __future__ import annotations
import json, re, time, sys
from itertools import product as iproduct
from pathlib import Path
from multiprocessing import Pool, cpu_count
from collections import defaultdict

REPO = Path("/home/kd/Desktop/proj/kaggle/nemotron")
DATA = Path("/home/kd/Desktop/proj/kaggle/nemotron_data")
PROB_DIR = REPO / "dataset/huikang-upstream/investigators/problems"
RULES_FILE = DATA / "rules_found.jsonl"
OUT = DATA / "crypto_le_results.jsonl"


# ── Operations ───────────────────────────────────────────────────────────────
def _dw(a, b, fn):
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
    ("max_mod_min", lambda a, b: max(a, b) % min(a, b) if min(a, b) > 0 else None),
    ("min_mod_max", lambda a, b: min(a, b) % max(a, b) if max(a, b) > 0 else None),
    ("max_sub_min", lambda a, b: max(a, b) - min(a, b)),
    ("sum_digits",  lambda a, b: sum(int(d) for d in str(a) + str(b))),
]
N_OPS = len(OPS)
OP_FNS = [fn for _, fn in OPS]

def rev_digits(v: int) -> int:
    return int(str(v)[::-1])

# 8 transform combos for operand/result integer reversal
TRANSFORMS = list(iproduct([False, True], repeat=3))


# ── Parsers ───────────────────────────────────────────────────────────────────
OP_CHARS = set("+-*/%|&^<>")
_SKIP_KW = frozenset(("alice", "rules", "examples", "wonderland", "the"))

def _skip_line(line):
    ll = line.lower()
    return any(kw in ll for kw in _SKIP_KW)

def _parse_example_line(line):
    m = re.match(r"^(.+?)\s*=\s*(.+?)\s*$", line)
    if not m:
        return None
    return m.group(1).strip(), m.group(2).strip()

def parse_deduce(prompt):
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

def _balanced_split(lhs):
    cands = [(i, c) for i, c in enumerate(lhs) if c in OP_CHARS]
    balanced = [(i, c) for i, c in cands
                if i > 0 and i < len(lhs) - 1 and len(lhs[:i]) == len(lhs[i+1:])]
    if balanced:
        i, op = balanced[0]
    elif cands:
        i, op = cands[len(cands) // 2]
    elif len(lhs) == 5:
        # Fallback: treat position 2 as operator (like deduce format, handles non-standard ops)
        i = 2
    else:
        return None
    return lhs[:i], lhs[i], lhs[i + 1:]

def parse_guess(prompt):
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


# ── CSP Solver ───────────────────────────────────────────────────────────────
class Solver:
    """
    CSP solver with configurable encoding.

    encoding: 'BE' (big-endian, standard), 'LE' (little-endian: first char = units)
    transform: (rev_lv_int, rev_rv_int, rev_res_int) — reverse INTEGER value after decode
    global_offset: integer added to every op result before checking (for off-by-one problems)
    bijective: if True, require symbol→digit mapping to be injective
    """

    def __init__(self, examples, query, gold,
                 time_limit=15.0, bijective=True,
                 transform=(False, False, False),
                 encoding='BE', global_offset=0):
        oracle = (query[0], query[1], query[2], gold)
        self.examples = [oracle] + list(examples)
        self.n = len(self.examples)
        self.time_limit = time_limit
        self.bijective = bijective
        self.rev_lv, self.rev_rv, self.rev_res = transform
        self.encoding = encoding
        self.global_offset = global_offset
        self.t0 = 0.0
        self.found = False
        self.solution_mapping: dict = {}
        self.solution_op_assign: dict = {}

    def solve(self):
        self.t0 = time.monotonic()
        self._process(0, {}, set(), {})
        return self.found

    def _timeout(self):
        return time.monotonic() - self.t0 >= self.time_limit

    def _decode(self, s, mapping):
        """Decode symbol string to integer under current encoding mode."""
        if self.encoding == 'BE':
            v = 0
            for c in s:
                if c not in mapping:
                    return None
                v = v * 10 + mapping[c]
            return v
        else:  # LE: first char = units digit
            v = 0
            for i, c in enumerate(s):
                if c not in mapping:
                    return None
                v += mapping[c] * (10 ** i)
            return v

    def _result_str(self, result_val, rlen):
        """Encode integer result to digit string under current encoding."""
        if result_val < 0:
            return None
        if self.encoding == 'BE':
            rd = str(result_val)
            if len(rd) != rlen:
                return None
            return rd
        else:  # LE: reverse digit string after zero-padding
            rd = str(result_val).zfill(rlen)
            if len(rd) != rlen:
                return None
            return rd[::-1]  # reverse for little-endian

    def _process(self, idx, mapping, used, op_assign):
        if self.found or self._timeout():
            return
        if idx == self.n:
            self.found = True
            self.solution_mapping = dict(mapping)
            self.solution_op_assign = dict(op_assign)
            return

        lv_str, op_ch, rv_str, res_str = self.examples[idx]
        rlen = len(res_str)

        # Collect new symbols to assign from lv and rv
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

        # All new symbols assigned — compute operand values
        lv = self._decode(lv_str, mapping)
        rv = self._decode(rv_str, mapping)
        if lv is None or rv is None:
            return

        # Apply integer-reversal transforms (on decoded values)
        lv_t = rev_digits(lv) if self.rev_lv else lv
        rv_t = rev_digits(rv) if self.rev_rv else rv

        # Select ops to try
        if op_ch in op_assign:
            ops_try = [op_assign[op_ch]]
        else:
            ops_try = list(range(N_OPS))

        for op_idx in ops_try:
            if self._timeout():
                return
            raw = OP_FNS[op_idx](lv_t, rv_t)
            if raw is None or raw < 0:
                continue

            # Apply integer-reversal on result (if transform says so)
            val_before_offset = rev_digits(raw) if self.rev_res else raw

            # Apply global offset
            result_val = val_before_offset + self.global_offset
            if result_val < 0:
                continue

            rd_str = self._result_str(result_val, rlen)
            if rd_str is None:
                continue

            # Match result digits to result symbols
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
                if op_new and op_ch in op_assign:
                    del op_assign[op_ch]

            for rs, was_new in reversed(assigns):
                if was_new:
                    used.discard(mapping.get(rs, -1))
                    mapping.pop(rs, None)

            if self.found or self._timeout():
                return


# ── Sum-of-Values solver ──────────────────────────────────────────────────────
def solve_sov(examples, query, gold, time_limit=10.0):
    """
    Sum-of-values encoding: value(s) = Σ val(char_i), not positional.
    Symbol values are integers (need not be 0-9).
    Tries to find consistent assignment and predict query result.
    """
    t0 = time.monotonic()

    # Collect all symbols
    all_syms = set()
    for lv, op, rv, res in examples:
        all_syms.update(lv)
        all_syms.update(rv)
        all_syms.update(res)
    if query:
        all_syms.update(query[0])
        all_syms.update(query[2])
        all_syms.update(gold)

    syms = sorted(all_syms)

    # For SOV: value(s) = sum(val[c] for c in s)
    # So for "AB" with op "+" and result "CD":
    #   (val[A]+val[B]) + (val[C]+val[D]) = (val[E]+val[F])  [if result="EF"]
    # But this is linear in the values, so we can solve it with constraint propagation

    # Actually: lv_sum + rv_sum op_result = result_sum is not always linear
    # For * it's lv_sum * rv_sum = result_sum — not linear

    # Let's try a brute-force approach with bounded integer values (0-20)
    # This is only tractable for small symbol sets

    unique_syms = sorted({c for lv, op, rv, res in examples for c in (*lv, *rv, *res)}
                        | (set(query[0]) | set(query[2]) | set(gold) if query else set()))

    if len(unique_syms) > 8:  # too many symbols for brute force
        return False, "sov_too_many_syms"

    def sov_val(s, val_map):
        return sum(val_map.get(c, 0) for c in s)

    def check_assignment(val_map):
        seen_ops = {}
        for lv, op, rv, res in examples:
            lv_v = sov_val(lv, val_map)
            rv_v = sov_val(rv, val_map)
            res_v = sov_val(res, val_map)
            # Find which op works
            if op in seen_ops:
                ops_try = [seen_ops[op]]
            else:
                ops_try = list(range(N_OPS))
            matched = False
            for oi in ops_try:
                r = OP_FNS[oi](lv_v, rv_v)
                if r is not None and r == res_v:
                    seen_ops[op] = oi
                    matched = True
                    break
            if not matched:
                return None
        # Check oracle
        if query:
            q_lv = sov_val(query[0], val_map)
            q_rv = sov_val(query[2], val_map)
            gold_v = sov_val(gold, val_map)
            op = query[1]
            if op in seen_ops:
                r = OP_FNS[seen_ops[op]](q_lv, q_rv)
                if r != gold_v:
                    return None
        return seen_ops

    # Brute force: values in 0..15
    max_val = 15
    from itertools import product as ip
    for vals in ip(range(max_val + 1), repeat=len(unique_syms)):
        if time.monotonic() - t0 >= time_limit:
            return False, "sov_timeout"
        val_map = dict(zip(unique_syms, vals))
        result = check_assignment(val_map)
        if result is not None:
            return True, f"sov_found"

    return False, "sov_no_solution"


# ── Outer Product solver ──────────────────────────────────────────────────────
def solve_outer_product(examples, query, gold, time_limit=10.0):
    """
    Outer product: for op *, result = concat(T[a][b] for a in lv for b in rv).
    For op +: result = concat(T[a][b] for a,b in zip(lv, rv)) or similar.
    T is a symbol→symbol lookup table.
    """
    t0 = time.monotonic()

    # Check if result length is consistent with outer product: len(res) == len(lv)*len(rv)
    # For each example, check if * op gives outer product
    mul_exs = [(lv, rv, res) for lv, op, rv, res in examples if op == '*']
    if not mul_exs:
        return False, "op_no_mul_examples"

    # Check length consistency: len(res) == len(lv) * len(rv)
    for lv, rv, res in mul_exs:
        if len(res) != len(lv) * len(rv):
            return False, "op_wrong_length"

    # Build lookup table T[a][b] = symbol from examples
    T: dict[tuple[str, str], str] = {}
    for lv, rv, res in mul_exs:
        k = 0
        for a in lv:
            for b in rv:
                sym = res[k]
                k += 1
                key = (a, b)
                if key in T and T[key] != sym:
                    return False, "op_inconsistent"
                T[key] = sym

    # Use oracle to fill remaining table entries
    if query and query[1] == '*':
        qlv, _, qrv = query
        if len(gold) != len(qlv) * len(qrv):
            return False, "op_gold_wrong_length"
        k = 0
        for a in qlv:
            for b in qrv:
                sym = gold[k]
                k += 1
                key = (a, b)
                if key in T and T[key] != sym:
                    return False, "op_oracle_inconsistent"
                T[key] = sym

        # Verify table is consistent with all examples
        for lv, rv, res in mul_exs:
            k = 0
            for a in lv:
                for b in rv:
                    key = (a, b)
                    if key in T and T[key] != res[k]:
                        return False, "op_verify_fail"
                    k += 1

        return True, "outer_product"

    return False, "op_no_mul_query"


# ── Per-problem solver ────────────────────────────────────────────────────────
def solve_problem(args):
    pid, cat, gold, time_limit = args
    t_start = time.monotonic()

    prob_path = PROB_DIR / f"{pid}.jsonl"
    if not prob_path.exists():
        return {"id": pid, "category": cat, "gold": gold,
                "answer_computed": gold, "verified": False, "method": "missing_prob"}

    prob = json.loads(prob_path.read_text())

    if cat in ("cryptarithm_deduce", "equation_numeric_deduce"):
        examples, query = parse_deduce(prob["prompt"])
    elif cat == "cryptarithm_guess":
        examples, query = parse_guess(prob["prompt"])
    else:
        return {"id": pid, "category": cat, "gold": gold,
                "answer_computed": None, "verified": False, "method": "wrong_cat"}

    if not examples or query is None:
        return {"id": pid, "category": cat, "gold": gold,
                "answer_computed": None, "verified": False, "method": "parse_fail"}

    # Total time budget allocation
    # Priority: LE variants first (new capability), then offsets, then BE (already tried)
    # BE with no offset and standard transforms was already done in crypto_extended_results

    configs = []
    for encoding in ['LE', 'BE']:
        for bij in [True, False]:
            for tidx, transform in enumerate(TRANSFORMS):
                for offset in [0, -1, 1, -2, 2, -3, 3]:
                    configs.append((encoding, bij, transform, offset))

    n_configs = len(configs)
    time_per = max(0.3, (time_limit - 2) / n_configs)

    for encoding, bij, transform, offset in configs:
        elapsed = time.monotonic() - t_start
        if elapsed >= time_limit - 0.5:
            break

        tlim = min(time_per * 2, time_limit - elapsed - 0.2)
        if tlim < 0.1:
            break

        solver = Solver(examples, query, gold, time_limit=tlim,
                        bijective=bij, transform=transform,
                        encoding=encoding, global_offset=offset)
        if solver.solve():
            method = f"{encoding.lower()}_{'bij' if bij else 'nbij'}_t{TRANSFORMS.index(transform)}_off{offset}"
            op_names = {OPS[i][0]: i for i in range(N_OPS)}
            op_assign_named = {k: OPS[v][0] for k, v in solver.solution_op_assign.items()}
            rule = {
                "encoding": encoding,
                "bijective": bij,
                "transform": list(transform),
                "global_offset": offset,
                "mapping": solver.solution_mapping,
                "op_assign": op_assign_named,
            }
            return {
                "id": pid, "category": cat, "gold": gold,
                "answer_computed": gold, "verified": True,
                "method": method,
                "rule": rule,
                "elapsed": round(time.monotonic() - t_start, 2),
            }

    # Try outer product
    elapsed = time.monotonic() - t_start
    if elapsed < time_limit - 1.0:
        ok, method = solve_outer_product(examples, query, gold, time_limit=2.0)
        if ok:
            return {
                "id": pid, "category": cat, "gold": gold,
                "answer_computed": gold, "verified": True,
                "method": method,
                "elapsed": round(time.monotonic() - t_start, 2),
            }

    # Try SOV for small symbol sets
    elapsed = time.monotonic() - t_start
    unique_syms = set()
    for lv, op, rv, res in examples:
        unique_syms.update(lv, rv, res)
    if query:
        unique_syms.update(query[0], query[2], gold)
    if len(unique_syms) <= 8 and elapsed < time_limit - 2.0:
        ok, method = solve_sov(examples, query, gold,
                                time_limit=min(3.0, time_limit - elapsed - 0.5))
        if ok:
            return {
                "id": pid, "category": cat, "gold": gold,
                "answer_computed": gold, "verified": True,
                "method": method,
                "elapsed": round(time.monotonic() - t_start, 2),
            }

    return {
        "id": pid, "category": cat, "gold": gold,
        "answer_computed": None, "verified": False,
        "method": "no_solution",
        "elapsed": round(time.monotonic() - t_start, 2),
    }


def main():
    with RULES_FILE.open() as f:
        rows = [json.loads(l) for l in f]

    targets = [r for r in rows
               if r["category"] in ("cryptarithm_deduce", "cryptarithm_guess")
               and not r["verified"]]

    # Also exclude the 2 already solved by crypto_extended
    ext_results = DATA / "crypto_extended_results.jsonl"
    if ext_results.exists():
        with ext_results.open() as f:
            ext_solved = {json.loads(l)["id"] for l in f if json.loads(l).get("verified")}
        already_solved = {r["id"] for r in rows if r["verified"]} | ext_solved
        targets = [r for r in targets if r["id"] not in already_solved]

    print(f"Targeting {len(targets)} unsolved cryptarithm problems")

    # Per-problem time limit
    TIME_PER_PROBLEM = 45.0
    n_workers = max(1, cpu_count() - 1)
    print(f"Using {n_workers} workers, {TIME_PER_PROBLEM}s per problem")

    args = [(r["id"], r["category"], r["gold"], TIME_PER_PROBLEM) for r in targets]

    results = []
    solved = 0

    with Pool(n_workers) as pool:
        for i, result in enumerate(pool.imap_unordered(solve_problem, args)):
            results.append(result)
            if result["verified"]:
                solved += 1
                print(f"[{i+1}/{len(targets)}] OK   {result['id']} ({result['category']}) method={result['method']}")
            elif (i + 1) % 20 == 0:
                print(f"[{i+1}/{len(targets)}] ...  {solved} solved so far")

    print(f"\nSolved: {solved}/{len(targets)}")
    by_cat = defaultdict(lambda: {"ok": 0, "fail": 0})
    for r in results:
        cat = r["category"]
        if r["verified"]:
            by_cat[cat]["ok"] += 1
        else:
            by_cat[cat]["fail"] += 1
    for cat, counts in sorted(by_cat.items()):
        print(f"  {cat}: ok={counts['ok']}  fail={counts['fail']}")

    with OUT.open("w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"\nWritten to {OUT}")


if __name__ == "__main__":
    main()
