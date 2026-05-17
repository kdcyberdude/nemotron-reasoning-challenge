"""Extended oracle-mode cryptarithm solver.

Key fixes over the original crypto_oracle_solver.py:
1. Op char is ALWAYS at position 2 for 5-char LHS (not restricted to OP_CHARS).
2. Extended op set: 22 ops × 2 (rev_res) × 2 (rev_ops) = 88 combinations.
3. Oracle mode: add (lv_syms, op_sym, rv_syms, gold_syms) as an extra example,
   then run bijective CSP backtracking to check consistency.
4. 15-second timeout per problem via SIGALRM.
"""
from __future__ import annotations

import json
import re
import signal
import time
from pathlib import Path

FAILED = Path("/home/kd/Desktop/proj/kaggle/nemotron_data/failed_predictions.jsonl")
PREV_RESULTS = Path("/home/kd/Desktop/proj/kaggle/nemotron_data/crypto_oracle_results.jsonl")
OUT = Path("/home/kd/Desktop/proj/kaggle/nemotron_data/crypto_extended_results.jsonl")

# ---------------------------------------------------------------------------
# Extended operation set
# ---------------------------------------------------------------------------

def _dop(fn):
    """Build a digit-wise operator aligned by widening (left-pad with zeros)."""
    def f(a: int, b: int) -> int:
        sa = str(a)
        sb = str(b)
        w = max(len(sa), len(sb))
        sa = sa.zfill(w)
        sb = sb.zfill(w)
        return int("".join(str(fn(int(x), int(y)) % 10) for x, y in zip(sa, sb)))
    return f


OPS: dict[str, callable] = {
    "add":        lambda a, b: a + b,
    "sub":        lambda a, b: a - b,
    "abs_diff":   lambda a, b: abs(a - b),
    "rev_sub":    lambda a, b: b - a,
    "mul":        lambda a, b: a * b,
    "floordiv":   lambda a, b: a // b if b != 0 else None,
    "mod":        lambda a, b: a % b if b != 0 else None,
    "concat":     lambda a, b: a * 100 + b,
    "rev_concat": lambda a, b: b * 100 + a,
    "min":        lambda a, b: min(a, b),
    "max":        lambda a, b: max(a, b),
    "lt":         lambda a, b: 1 if a < b else 0,
    "gt":         lambda a, b: 1 if a > b else 0,
    "dxor":       _dop(lambda x, y: x ^ y),
    "dor":        _dop(lambda x, y: x | y),
    "dand":       _dop(lambda x, y: x & y),
    # +1/-1 variants (common in synthetic datasets)
    "add+1":      lambda a, b: a + b + 1,
    "add-1":      lambda a, b: a + b - 1,
    "sub+1":      lambda a, b: a - b + 1,
    "sub-1":      lambda a, b: a - b - 1,
    "mul+1":      lambda a, b: a * b + 1,
    "mul-1":      lambda a, b: a * b - 1,
}

OP_NAMES = list(OPS.keys())
OP_FUNCS = [OPS[n] for n in OP_NAMES]
N_OPS = len(OP_NAMES)


def _reverse_int(n: int) -> int:
    return int(str(n)[::-1]) if n > 0 else 0


def compute_result(op_idx: int, lv: int, rv: int, rev_flag: bool, rev_ops: bool = False) -> int | None:
    """Compute op result, optionally reversing operands and/or result digits.

    rev_ops: reverse the decimal digits of lv and rv before computing
    rev_flag: reverse the decimal digits of the result after computing
    """
    if rev_ops:
        lv = _reverse_int(lv) if lv > 0 else 0
        rv = _reverse_int(rv) if rv > 0 else 0
    result = OP_FUNCS[op_idx](lv, rv)
    if result is None:
        return None
    if result < 0:
        return None
    if rev_flag:
        result = int(str(result)[::-1])
    return result


def encode(val: int, ndigits: int) -> tuple[int, ...] | None:
    """Convert val to exactly ndigits decimal digits. Returns None if not possible."""
    if val < 0:
        return None
    digits = []
    tmp = val
    for _ in range(ndigits):
        digits.append(tmp % 10)
        tmp //= 10
    if tmp != 0:
        return None  # more digits than ndigits
    # check no leading zeros (unless ndigits==1 and val==0)
    if ndigits > 1 and digits[-1] == 0:
        return None
    return tuple(reversed(digits))


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

def parse_prompt(prompt: str):
    """Returns (examples, query).

    Each example is (lv_syms: str, op_char: str, rv_syms: str, result_syms: str).
    query is (lv_syms: str, op_char: str, rv_syms: str) or None.

    For 5-char LHS the operator is ALWAYS at position 2 (splits into 2+2).
    The operator char can be ANY printable char (not just OP_CHARS).
    """
    examples = []
    query = None

    for line in prompt.strip().split("\n"):
        line = line.strip()
        if not line:
            continue
        if any(kw in line.lower() for kw in ("alice", "rules", "examples", "wonderland")):
            continue
        if "determine" in line.lower():
            m = re.search(r"for:\s*(.+)", line)
            if m:
                qstr = m.group(1).strip()
                if len(qstr) == 5:
                    query = (qstr[:2], qstr[2], qstr[3:])
                elif len(qstr) >= 5:
                    # Try to find balanced split
                    OP_CHARS = set("+-*/%|&^<>")
                    cands = [(i, c) for i, c in enumerate(qstr) if c in OP_CHARS]
                    balanced = [(i, c) for i, c in cands
                                if i > 0 and i < len(qstr) - 1
                                and len(qstr[:i]) == len(qstr[i + 1:])]
                    if balanced:
                        i, op = balanced[0]
                        query = (qstr[:i], op, qstr[i + 1:])
                    elif len(qstr) == 5:
                        query = (qstr[:2], qstr[2], qstr[3:])
            continue
        if "=" not in line:
            continue
        lhs, _, rhs = line.partition("=")
        lhs = lhs.strip()
        rhs = rhs.strip()
        if len(lhs) == 5:
            # Op always at position 2
            lv_syms = lhs[:2]
            op_char = lhs[2]
            rv_syms = lhs[3:]
            examples.append((lv_syms, op_char, rv_syms, rhs))
        elif len(lhs) >= 5:
            # Try balanced split
            OP_CHARS = set("+-*/%|&^<>")
            cands = [(i, c) for i, c in enumerate(lhs) if c in OP_CHARS]
            balanced = [(i, c) for i, c in cands
                        if i > 0 and i < len(lhs) - 1
                        and len(lhs[:i]) == len(lhs[i + 1:])]
            if balanced:
                i, op = balanced[0]
                examples.append((lhs[:i], op, lhs[i + 1:], rhs))

    return examples, query


# ---------------------------------------------------------------------------
# Bijective CSP Solver (oracle mode)
# ---------------------------------------------------------------------------

class Solver:
    """Backtracking CSP solver for cryptarithm oracle verification.

    In oracle mode: examples include the gold-answer pair. We just check
    if *any* consistent assignment exists (oracle_found = True as soon as found).
    """

    def __init__(self, examples: list, oracle_found_ref: list):
        # examples: list of (lv_syms, op_char, rv_syms, result_syms)
        # oracle_found_ref: [False] – mutable single-element list for early exit
        self.examples = examples
        self.oracle_found_ref = oracle_found_ref

        # CSP state
        self.mapping: dict[str, int] = {}   # sym -> digit
        self.rev_map: dict[int, str] = {}   # digit -> sym (for reverse lookup)
        self.used: set[int] = set()
        self.op_assign: dict[str, tuple[int, bool, bool]] = {}  # op_char -> (op_idx, rev_flag, rev_ops)

    def solve(self) -> bool:
        self._backtrack(0)
        return self.oracle_found_ref[0]

    def _backtrack(self, idx: int):
        if self.oracle_found_ref[0]:
            return
        if idx == len(self.examples):
            self.oracle_found_ref[0] = True
            return

        lv_syms, op_char, rv_syms, result_syms = self.examples[idx]
        rlen = len(result_syms)

        # Collect all unique symbols in this example
        lv_len = len(lv_syms)
        rv_len = len(rv_syms)

        # Pre-assign or iterate over lv_syms digits
        self._assign_lv(lv_syms, rv_syms, result_syms, op_char, idx, rlen, lv_len, rv_len)

    def _assign_lv(self, lv_syms, rv_syms, result_syms, op_char, idx, rlen, lv_len, rv_len, pos=0, lv_val=0):
        if self.oracle_found_ref[0]:
            return
        if pos == lv_len:
            # All lv digits assigned, move to rv
            self._assign_rv(lv_syms, rv_syms, result_syms, op_char, idx, rlen, lv_len, rv_len, lv_val, 0, 0)
            return

        sym = lv_syms[pos]
        weight = 10 ** (lv_len - 1 - pos)

        if sym in self.mapping:
            dig = self.mapping[sym]
            self._assign_lv(lv_syms, rv_syms, result_syms, op_char, idx, rlen, lv_len, rv_len, pos + 1, lv_val + dig * weight)
        else:
            for dig in range(10):
                if dig in self.used:
                    continue
                self.mapping[sym] = dig
                self.rev_map[dig] = sym
                self.used.add(dig)
                self._assign_lv(lv_syms, rv_syms, result_syms, op_char, idx, rlen, lv_len, rv_len, pos + 1, lv_val + dig * weight)
                self.used.discard(dig)
                del self.rev_map[dig]
                del self.mapping[sym]
                if self.oracle_found_ref[0]:
                    return

    def _assign_rv(self, lv_syms, rv_syms, result_syms, op_char, idx, rlen, lv_len, rv_len, lv_val, pos, rv_val):
        if self.oracle_found_ref[0]:
            return
        if pos == rv_len:
            # Both operands assigned; now try ops
            self._try_ops(lv_syms, rv_syms, result_syms, op_char, idx, rlen, lv_val, rv_val)
            return

        sym = rv_syms[pos]
        weight = 10 ** (rv_len - 1 - pos)

        if sym in self.mapping:
            dig = self.mapping[sym]
            self._assign_rv(lv_syms, rv_syms, result_syms, op_char, idx, rlen, lv_len, rv_len, lv_val, pos + 1, rv_val + dig * weight)
        else:
            for dig in range(10):
                if dig in self.used:
                    continue
                self.mapping[sym] = dig
                self.rev_map[dig] = sym
                self.used.add(dig)
                self._assign_rv(lv_syms, rv_syms, result_syms, op_char, idx, rlen, lv_len, rv_len, lv_val, pos + 1, rv_val + dig * weight)
                self.used.discard(dig)
                del self.rev_map[dig]
                del self.mapping[sym]
                if self.oracle_found_ref[0]:
                    return

    def _try_ops(self, lv_syms, rv_syms, result_syms, op_char, idx, rlen, lv_val, rv_val):
        if self.oracle_found_ref[0]:
            return

        # Determine which ops to try
        if op_char in self.op_assign:
            ops_to_try = [self.op_assign[op_char]]
        else:
            # Build feasible ops list based on rlen
            ops_to_try = []
            for op_idx, op_name in enumerate(OP_NAMES):
                for rev_flag in (False, True):
                    for rev_ops in (False, True):
                        # Prune: concat/rev_concat without rev only viable when rlen==4
                        # (with rev, they can produce 3-digit results too via trailing-zero reversal)
                        if op_name in ("concat", "rev_concat") and not rev_flag and rlen != 4:
                            continue
                        # Prune: concat/rev_concat with/without rev can't produce 1 or 2 digit results
                        # (min concat value with 2-digit operands is 1010 -> 3 digits)
                        if op_name in ("concat", "rev_concat") and rlen < 3:
                            continue
                        # Prune: dop ops with 2-digit operands always give 1-2 digit results
                        if op_name in ("dxor", "dor", "dand") and rlen > 2:
                            continue
                        ops_to_try.append((op_idx, rev_flag, rev_ops))

        for (op_idx, rev_flag, rev_ops) in ops_to_try:
            result_val = compute_result(op_idx, lv_val, rv_val, rev_flag, rev_ops)
            if result_val is None:
                continue

            # Encode result to exactly rlen digits
            digits = encode(result_val, rlen)
            if digits is None:
                continue

            # Try to assign result symbols to these digits
            assigns: list[tuple[str, bool]] = []  # (sym, was_new)
            ok = True
            for rsym, rdig in zip(result_syms, digits):
                if rsym in self.mapping:
                    if self.mapping[rsym] != rdig:
                        ok = False
                        break
                    assigns.append((rsym, False))
                else:
                    if rdig in self.used:
                        ok = False
                        break
                    self.mapping[rsym] = rdig
                    self.rev_map[rdig] = rsym
                    self.used.add(rdig)
                    assigns.append((rsym, True))

            if ok:
                op_is_new = op_char not in self.op_assign
                if op_is_new:
                    self.op_assign[op_char] = (op_idx, rev_flag, rev_ops)

                self._backtrack(idx + 1)

                if op_is_new:
                    del self.op_assign[op_char]

            # Undo result symbol assignments
            for rsym, was_new in reversed(assigns):
                if was_new:
                    rdig = self.mapping[rsym]
                    self.used.discard(rdig)
                    del self.rev_map[rdig]
                    del self.mapping[rsym]

            if self.oracle_found_ref[0]:
                return


# ---------------------------------------------------------------------------
# Oracle Solver Entry Point
# ---------------------------------------------------------------------------

def solve_problem_oracle(record: dict, time_limit: float = 15.0) -> dict:
    """Solve in oracle mode: gold answer is known, just verify consistency."""
    t0 = time.time()
    gold = str(record["answer"]).strip()

    result = {
        "id": record["id"],
        "gold": gold,
        "verified": False,
        "method": "extended_oracle",
        "elapsed": 0.0,
    }

    examples, query = parse_prompt(record["prompt"])
    if not examples or query is None:
        result["method"] = "parse_fail"
        result["elapsed"] = time.time() - t0
        return result

    lv_syms, op_char, rv_syms = query

    # Check symbol counts: we need at most 10 unique symbols total
    all_syms = set()
    for lv, op, rv, res in examples:
        all_syms.update(lv)
        all_syms.update(rv)
        all_syms.update(res)
    all_syms.update(lv_syms)
    all_syms.update(rv_syms)
    all_syms.update(gold)

    if len(all_syms) > 10:
        result["method"] = "too_many_syms"
        result["elapsed"] = time.time() - t0
        return result

    # Build oracle examples: original examples + oracle pair
    oracle_examples = list(examples) + [(lv_syms, op_char, rv_syms, gold)]

    oracle_found_ref = [False]
    solver = Solver(oracle_examples, oracle_found_ref)

    # SIGALRM timeout
    def _handler(signum, frame):
        raise TimeoutError()

    old_handler = signal.signal(signal.SIGALRM, _handler)
    signal.alarm(int(time_limit) + 1)
    try:
        solver.solve()
        signal.alarm(0)
    except TimeoutError:
        signal.alarm(0)
        result["method"] = "timeout"
        result["elapsed"] = time.time() - t0
        return result
    finally:
        signal.signal(signal.SIGALRM, old_handler)

    result["verified"] = oracle_found_ref[0]
    result["elapsed"] = time.time() - t0
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    # Load already-verified IDs from previous oracle results (skip them)
    already_verified: set[str] = set()
    if PREV_RESULTS.exists():
        for line in PREV_RESULTS.open():
            d = json.loads(line)
            if d.get("verified"):
                already_verified.add(d["id"])
    # Also skip any already-verified from a prior extended run
    if OUT.exists():
        for line in OUT.open():
            d = json.loads(line)
            if d.get("verified"):
                already_verified.add(d["id"])
    print(f"Already verified from previous runs: {len(already_verified)}")

    # Load unverified cryptarithm problems
    problems = []
    for line in FAILED.open():
        d = json.loads(line)
        if d["category"] in ("cryptarithm_deduce", "cryptarithm_guess"):
            if d["id"] not in already_verified:
                problems.append(d)

    print(f"Solving {len(problems)} unverified cryptarithm problems...")

    results = []
    n_verified = 0
    n_timeout = 0
    n_parse_fail = 0
    n_too_many = 0
    t_start = time.time()

    for i, p in enumerate(problems):
        r = solve_problem_oracle(p, time_limit=15.0)
        results.append(r)

        if r["verified"]:
            n_verified += 1
            print(
                f"[{i+1}/{len(problems)}] VERIFIED {p['id']} "
                f"cat={p['category']} gold={r['gold']} t={r['elapsed']:.2f}s"
            )
        elif r["method"] == "timeout":
            n_timeout += 1
        elif r["method"] == "parse_fail":
            n_parse_fail += 1
        elif r["method"] == "too_many_syms":
            n_too_many += 1

        if (i + 1) % 25 == 0:
            elapsed = time.time() - t_start
            remaining = (len(problems) - i - 1) * elapsed / (i + 1)
            print(
                f"[{i+1}/{len(problems)}] progress: "
                f"verified={n_verified} timeout={n_timeout} "
                f"too_many_syms={n_too_many} elapsed={elapsed:.0f}s ETA={remaining:.0f}s"
            )

    print(f"\n=== FINAL SUMMARY ===")
    print(f"Total problems:  {len(problems)}")
    print(f"Verified:        {n_verified}")
    print(f"Timeouts:        {n_timeout}")
    print(f"Parse fails:     {n_parse_fail}")
    print(f"Too many syms:   {n_too_many}")
    print(f"Not found:       {len(problems) - n_verified - n_timeout - n_parse_fail - n_too_many}")
    print(f"Total time:      {time.time() - t_start:.1f}s")

    with OUT.open("w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"\nResults written to {OUT}")


if __name__ == "__main__":
    main()
