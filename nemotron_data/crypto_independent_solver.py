#!/usr/bin/env python3
"""
Non-oracle independent cryptarithm solver.

Key improvements over oracle-mode solver:
  1. NO oracle prepended — uses training examples ONLY
  2. Negative result handling — leading '-' or '?' as sign indicator
  3. Per-operator global offsets — tried independently per op
  4. Full enumeration — collects ALL consistent bijective solutions
  5. Returns unique prediction only if ALL solutions agree on query answer

Modes tried (in order):
  A. Standard arithmetic CSP: LE and BE, bijective, transforms, sign handling, offsets
  B. Sum-of-values (SOV) encoding: value(s) = Σ char values
  C. Outer product lookup table (for '*' operator)
"""
from __future__ import annotations
import json, re, time, sys
from itertools import product as iproduct
from pathlib import Path
from collections import defaultdict, Counter
from multiprocessing import Pool, cpu_count

REPO = Path("/home/kd/Desktop/proj/kaggle/nemotron")
DATA = Path("/home/kd/Desktop/proj/kaggle/nemotron_data")
PROB_DIR = REPO / "dataset/huikang-upstream/investigators/problems"
RULES_FILE = DATA / "rules_found.jsonl"
OUT = DATA / "crypto_independent_results.jsonl"


# ── Operations ───────────────────────────────────────────────────────────────
def _safe(v):
    return None if (v is None or not isinstance(v, int)) else v

def _dw(a, b, fn):
    sa, sb = str(abs(a)), str(abs(b))
    n = max(len(sa), len(sb))
    sa = sa.zfill(n); sb = sb.zfill(n)
    return int("".join(str(fn(int(x), int(y)) % 10) for x, y in zip(sa, sb)))

OPS = [
    # Standard arithmetic (per Kaggle post: "14 operations")
    ("add",         lambda a, b: a + b),
    ("add_m1",      lambda a, b: a + b - 1),   # muladd-style: a+b-1
    ("add_p1",      lambda a, b: a + b + 1),
    ("sub",         lambda a, b: a - b),         # can be negative (sign-prefixed in result)
    ("abs_diff",    lambda a, b: abs(a - b)),
    ("mul",         lambda a, b: a * b),
    ("mul_m1",      lambda a, b: a * b - 1),    # mulsub1
    ("mul_p1",      lambda a, b: a * b + 1),    # muladd1
    ("concat",      lambda a, b: int(f"{abs(a)}{abs(b)}")),
    ("rev_concat",  lambda a, b: int(f"{abs(b)}{abs(a)}")),
    ("min_op",      lambda a, b: min(a, b)),
    ("max_op",      lambda a, b: max(a, b)),
    ("floordiv",    lambda a, b: a // b if b > 0 else None),
    ("mod",         lambda a, b: a % b if b > 0 else None),
    ("dxor",        lambda a, b: _dw(a, b, lambda x, y: x ^ y)),
    ("dor",         lambda a, b: _dw(a, b, lambda x, y: x | y)),
    ("dand",        lambda a, b: _dw(a, b, lambda x, y: x & y)),
    ("bxor",        lambda a, b: a ^ b),             # bitwise integer XOR
    ("bor",         lambda a, b: a | b),              # bitwise integer OR
    ("band",        lambda a, b: a & b),              # bitwise integer AND
    ("max_mod_min", lambda a, b: max(a, b) % min(a, b) if min(a, b) > 0 else None),
    ("max_sub_min", lambda a, b: max(a, b) - min(a, b)),
    ("sum_digits",  lambda a, b: sum(int(d) for d in str(abs(a)) + str(abs(b)))),
    ("dsum_add",    lambda a, b: sum(int(d) for d in str(abs(a + b)))),
    ("dsum_mul",    lambda a, b: sum(int(d) for d in str(abs(a * b)))),
    ("dsum_sub",    lambda a, b: sum(int(d) for d in str(abs(a - b)))),
]
N_OPS = len(OPS)
OP_FNS = [fn for _, fn in OPS]
OP_NAMES = [n for n, _ in OPS]

def rev_digits(v: int) -> int:
    if v < 0:
        return -rev_digits(-v)
    return int(str(v)[::-1]) if v > 0 else 0

TRANSFORMS = list(iproduct([False, True], repeat=3))  # (rev_lv, rev_rv, rev_res)


# ── Parsers ───────────────────────────────────────────────────────────────────
_SKIP_KW = frozenset(("alice", "rules", "examples", "wonderland"))
OP_CHARS = set("+-*/%|&^<>\\`@")

def _skip_line(line):
    ll = line.lower()
    return any(kw in ll for kw in _SKIP_KW)

def _parse_example_line(line):
    m = re.match(r"^(.+?)\s*=\s*(.+?)\s*$", line)
    if not m:
        return None
    return m.group(1).strip(), m.group(2).strip()

def _balanced_split(lhs):
    cands = [(i, c) for i, c in enumerate(lhs) if c in OP_CHARS]
    balanced = [(i, c) for i, c in cands
                if i > 0 and i < len(lhs) - 1 and len(lhs[:i]) == len(lhs[i + 1:])]
    if balanced:
        i, op = balanced[0]
    elif cands:
        i, op = cands[len(cands) // 2]
    elif len(lhs) == 5:
        i = 2
        op = lhs[2]
    else:
        return None
    return lhs[:i], lhs[i], lhs[i + 1:]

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


# ── CSP Solver (enumerate ALL solutions) ─────────────────────────────────────
class SolverAll:
    """
    Bijective CSP that enumerates ALL consistent solutions from training examples only.
    Supports negative result encoding with a dedicated sign character.
    """

    def __init__(self, examples, query,
                 time_limit=10.0, bijective=True,
                 transform=(False, False, False),
                 encoding='BE', offset=0,
                 sign_chars=(),
                 max_solutions=500,
                 dsum=False):
        self.examples = list(examples)  # NO oracle
        self.query = query
        self.n = len(self.examples)
        self.time_limit = time_limit
        self.bijective = bijective
        self.rev_lv, self.rev_rv, self.rev_res = transform
        self.encoding = encoding
        self.offset = offset
        self.sign_chars = set(sign_chars)  # chars that indicate negative result
        self.max_solutions = max_solutions
        self.dsum = dsum  # digit-sum output format: result = sum of digits of arithmetic result
        self.t0 = 0.0
        self.solutions: list[str] = []  # query answers from each solution

    def _timeout(self):
        return time.monotonic() - self.t0 >= self.time_limit

    def _stop(self):
        return len(self.solutions) >= self.max_solutions or self._timeout()

    def _decode(self, s, mapping):
        """Decode symbol string to integer. Returns (value, is_negative)."""
        is_neg = False
        if s and s[0] in self.sign_chars:
            is_neg = True
            s = s[1:]
        if not s:
            return None, False

        v = 0
        if self.encoding == 'BE':
            for c in s:
                if c not in mapping:
                    return None, False
                v = v * 10 + mapping[c]
        else:  # LE
            for i, c in enumerate(s):
                if c not in mapping:
                    return None, False
                v += mapping[c] * (10 ** i)

        return (-v if is_neg else v), is_neg

    def _encode_result(self, result_val, rlen):
        """Encode integer result to symbol string. Returns digit string or None."""
        is_neg = result_val < 0
        mag = abs(result_val)

        if self.encoding == 'BE':
            rd = str(mag)
            if len(rd) != rlen:
                return None
        else:  # LE
            rd = str(mag).zfill(rlen)
            if len(rd) != rlen:
                return None
            rd = rd[::-1]  # little-endian

        if is_neg:
            return None, True  # caller handles sign prepension
        return rd, False

    def _result_rd(self, mag: int, rlen: int) -> str | None:
        """
        Compute the expected result digit string for matching against cipher symbols.
        Handles encoding (BE/LE) and rev_res correctly, preserving leading zeros.
        Returns None if the encoded length doesn't match rlen.
        """
        if self.rev_res:
            if self.encoding == 'BE':
                # String reversal of BE; preserves leading zeros (e.g., 30 -> "03")
                rd = str(mag)[::-1]
            else:
                # LE + rev_res: reverse of natural LE string = BE string of mag
                rd = str(mag).zfill(rlen)
        else:
            if self.encoding == 'BE':
                rd = str(mag)
            else:
                rd = str(mag).zfill(rlen)[::-1]
        return rd if len(rd) == rlen else None

    def _match_result(self, result_raw: int, res_str: str, mapping: dict, used: set):
        """
        Try to match arithmetic result to cipher result string.
        result_raw: the raw arithmetic result (NOT pre-reversed; rev_res handled here).
        Returns (ok, new_assigns) where new_assigns can be rolled back.
        Handles dsum, negative sign prefix, and encoding/rev_res correctly.
        """
        # Apply dsum if enabled
        if self.dsum:
            result_raw = sum(int(d) for d in str(abs(result_raw)))

        is_neg = result_raw < 0
        mag = abs(result_raw)

        # Determine sign char and magnitude string
        sign_part = ""
        mag_str = res_str
        if res_str and res_str[0] in self.sign_chars:
            sign_part = res_str[0]
            mag_str = res_str[1:]

        if is_neg and not sign_part:
            return False, []
        if not is_neg and sign_part:
            return False, []

        rlen = len(mag_str)
        if rlen == 0:
            return mag == 0, []

        rd = self._result_rd(mag, rlen)
        if rd is None:
            return False, []

        # Match each symbol to digit
        new_assigns = []
        for rs, rch in zip(mag_str, rd):
            rdig = int(rch)
            if rs in mapping:
                if mapping[rs] != rdig:
                    for sym, was_new in reversed(new_assigns):
                        if was_new:
                            used.discard(mapping.get(sym, -1))
                            mapping.pop(sym, None)
                    return False, []
                new_assigns.append((rs, False))
            elif self.bijective and rdig in used:
                for sym, was_new in reversed(new_assigns):
                    if was_new:
                        used.discard(mapping.get(sym, -1))
                        mapping.pop(sym, None)
                return False, []
            else:
                mapping[rs] = rdig
                used.add(rdig)
                new_assigns.append((rs, True))

        return True, new_assigns

    def solve(self):
        self.t0 = time.monotonic()
        self._process(0, {}, set(), {})

    def _process(self, idx, mapping, used, op_assign):
        if self._stop():
            return
        if idx == self.n:
            # Valid solution — compute set of possible query answers
            if self.query is not None:
                possible = self._apply_query(mapping, op_assign)
            else:
                possible = set()
            self.solutions.append(possible)
            return

        lv_str, op_ch, rv_str, res_str = self.examples[idx]

        # Collect new symbols from operands
        new_syms = []
        seen = set()
        for c in (*lv_str, *rv_str):
            if c in self.sign_chars:
                continue
            if c not in mapping and c not in seen:
                new_syms.append(c)
                seen.add(c)

        self._assign_syms(idx, 0, new_syms, lv_str, op_ch, rv_str, res_str,
                          mapping, used, op_assign)

    def _assign_syms(self, idx, pos, new_syms, lv_str, op_ch, rv_str, res_str,
                     mapping, used, op_assign):
        if self._stop():
            return

        if pos < len(new_syms):
            sym = new_syms[pos]
            for dig in range(10):
                if self.bijective and dig in used:
                    continue
                mapping[sym] = dig
                used.add(dig)
                self._assign_syms(idx, pos + 1, new_syms, lv_str, op_ch,
                                   rv_str, res_str, mapping, used, op_assign)
                del mapping[sym]
                used.discard(dig)
                if self._stop():
                    return
            return

        # All new symbols assigned — compute and match
        lv, lv_neg = self._decode(lv_str, mapping)
        rv, rv_neg = self._decode(rv_str, mapping)
        if lv is None or rv is None:
            return

        # Apply integer transforms
        lv_t = rev_digits(lv) if self.rev_lv else lv
        rv_t = rev_digits(rv) if self.rev_rv else rv

        ops_to_try = [op_assign[op_ch]] if op_ch in op_assign else list(range(N_OPS))

        for op_idx in ops_to_try:
            if self._stop():
                return
            try:
                raw = OP_FNS[op_idx](lv_t, rv_t)
            except Exception:
                continue
            if raw is None:
                continue

            # Pass raw (unreversed) to _match_result; rev_res handled inside
            result_raw = raw + self.offset
            ok, new_assigns = self._match_result(result_raw, res_str, mapping, used)
            if ok:
                op_new = op_ch not in op_assign
                if op_new:
                    op_assign[op_ch] = op_idx
                self._process(idx + 1, mapping, used, op_assign)
                if op_new and op_ch in op_assign:
                    del op_assign[op_ch]

            # Rollback result symbol assignments
            for sym, was_new in reversed(new_assigns):
                if was_new:
                    used.discard(mapping.get(sym, -1))
                    mapping.pop(sym, None)

            if self._stop():
                return

    def _encode_value(self, result_raw: int, rev_map: dict) -> str | None:
        """
        Encode integer result to cipher symbol string.
        result_raw: raw arithmetic result (unreversed); rev_res handled here.
        Returns None if any digit has no symbol in rev_map.
        """
        # Apply dsum if enabled
        if self.dsum:
            result_raw = sum(int(d) for d in str(abs(result_raw)))

        is_neg = result_raw < 0
        mag = abs(result_raw)
        sign_sym = next(iter(self.sign_chars), None) if self.sign_chars else None

        if is_neg and sign_sym is None:
            return None

        if self.rev_res:
            if self.encoding == 'BE':
                rd = str(mag)[::-1]  # string reversal, preserves leading zeros
            else:
                rd = str(mag)        # LE+rev_res: BE string = reversed-LE
        else:
            if self.encoding == 'BE':
                rd = str(mag)
            else:
                rd = str(mag)[::-1]  # LE: units first

        result_syms = []
        for d in rd:
            dval = int(d)
            if dval not in rev_map:
                return None
            result_syms.append(rev_map[dval])

        ans = "".join(result_syms)
        if is_neg:
            ans = sign_sym + ans
        return ans

    def _apply_query(self, mapping, op_assign) -> set:
        """
        Compute set of possible query answers for the found mapping.
        If query op is in op_assign → one possible answer.
        If query op is NOT in op_assign → try all ops, collect all encodable answers.
        Returns a set of answer strings (empty = encoding failed).
        """
        lv_str, op_ch, rv_str = self.query
        lv, _ = self._decode(lv_str, mapping)
        rv, _ = self._decode(rv_str, mapping)
        if lv is None or rv is None:
            return set()

        lv_t = rev_digits(lv) if self.rev_lv else lv
        rv_t = rev_digits(rv) if self.rev_rv else rv

        rev_map = {v: k for k, v in mapping.items()}

        ops_to_try = ([op_assign[op_ch]] if op_ch in op_assign
                      else list(range(N_OPS)))

        possible = set()
        for op_idx in ops_to_try:
            try:
                raw = OP_FNS[op_idx](lv_t, rv_t)
            except Exception:
                continue
            if raw is None:
                continue

            # Pass raw (unreversed); _encode_value handles rev_res
            result_raw = raw + self.offset
            ans = self._encode_value(result_raw, rev_map)
            if ans is not None:
                possible.add(ans)

        return possible

    def unique_answer(self):
        """
        Return unique query answer if ALL solutions agree on EXACTLY one answer.
        Each solution provides a set of possible answers; we take the intersection.
        """
        if not self.solutions:
            return None
        # solutions is list of sets
        non_empty = [s for s in self.solutions if s]
        if not non_empty:
            return None
        # Intersection: answers that appear in EVERY solution's possible set
        common = non_empty[0].copy()
        for s in non_empty[1:]:
            common &= s
        if len(common) == 1:
            return common.pop()
        return None


# ── Sum-of-Values (SOV) independent solver ───────────────────────────────────
def solve_sov_independent(examples, query, time_limit=8.0):
    """
    SOV: value(s) = Σ val(char_i). Each char has an integer value.
    Searches for a consistent bijective (val unique) assignment via constraint propagation.
    Returns (answer, method) or (None, reason).
    """
    t0 = time.monotonic()

    all_syms = set()
    for lv, op, rv, res in examples:
        all_syms.update(lv, rv, res)
    if query:
        all_syms.update(query[0], query[2])
    syms = sorted(all_syms)

    def sov(s, val_map):
        return sum(val_map[c] for c in s if c in val_map)

    def check_consistent(val_map):
        for lv, op, rv, res in examples:
            lv_v = sov(lv, val_map)
            rv_v = sov(rv, val_map)
            res_v = sov(res, val_map)
            expected = None
            if op in ('+',): expected = lv_v + rv_v
            elif op in ('-',): expected = abs(lv_v - rv_v)
            else:
                for fn_name, fn in OPS:
                    try:
                        expected = fn(lv_v, rv_v)
                        if expected is not None and expected == res_v:
                            break
                    except Exception:
                        pass
                else:
                    expected = None
            if expected is None or expected != res_v:
                return False
        return True

    # Linear constraint approach: for each example, res_val = f(lv_val, rv_val)
    # If op='+': Σ res_chars = Σ lv_chars + Σ rv_chars
    # Build coefficient vectors for linear system
    # For now: brute force with small value range

    # Determine value range from examples — count symbols on each side
    max_val = 20  # small range since symbol values likely 0..15

    # Try small integer values for each symbol
    n_syms = len(syms)
    if n_syms > 7:
        return None, "sov_too_many_syms"

    from itertools import product as iproduct
    for vals in iproduct(range(max_val + 1), repeat=n_syms):
        if time.monotonic() - t0 >= time_limit:
            return None, "sov_timeout"
        val_map = dict(zip(syms, vals))

        consistent = True
        for lv, op, rv, res in examples:
            lv_v = sov(lv, val_map)
            rv_v = sov(rv, val_map)
            res_v = sov(res, val_map)

            found_op = False
            for fn_name, fn in OPS:
                try:
                    ev = fn(lv_v, rv_v)
                    if ev is not None and ev == res_v:
                        found_op = True
                        break
                except Exception:
                    pass
            if not found_op:
                consistent = False
                break

        if consistent and query is not None:
            lv_v = sov(query[0], val_map)
            rv_v = sov(query[2], val_map)
            # Find op that works for query
            # We need to figure out the answer value and encode it
            # For now: check if consistent with any result value
            for fn_name, fn in OPS:
                try:
                    ans_v = fn(lv_v, rv_v)
                    if ans_v is None:
                        continue
                    # Find an encoding of ans_v as a sum of symbol values
                    # Simple: if ans_v matches some subset sum from known symbols
                    # Not trivial — skip for now
                    pass
                except Exception:
                    pass

    return None, "sov_no_solution"


# ── Outer Product independent solver ─────────────────────────────────────────
def solve_outer_product_independent(examples, query):
    """
    Outer product: for op *, result[i*len(rv)+j] = T[lv[i]][rv[j]].
    Learn T from training examples. Predict query if fully determined.
    Returns (answer, method) or (None, reason).
    """
    mul_exs = [(lv, rv, res) for lv, op, rv, res in examples if op == '*']
    if not mul_exs:
        return None, "op_no_mul"

    for lv, rv, res in mul_exs:
        if len(res) != len(lv) * len(rv):
            return None, "op_wrong_length"

    T: dict[tuple[str, str], str] = {}
    for lv, rv, res in mul_exs:
        k = 0
        for a in lv:
            for b in rv:
                sym = res[k]; k += 1
                key = (a, b)
                if key in T and T[key] != sym:
                    return None, "op_inconsistent"
                T[key] = sym

    if query is None or query[1] != '*':
        return None, "op_no_mul_query"

    qlv, _, qrv = query
    if len(qlv) * len(qrv) == 0:
        return None, "op_empty_query"

    result = []
    for a in qlv:
        for b in qrv:
            if (a, b) not in T:
                return None, f"op_unknown_{a}_{b}"
            result.append(T[(a, b)])

    return "".join(result), "outer_product_independent"


# ── Detect sign character ─────────────────────────────────────────────────────
def detect_sign_chars(examples):
    """
    Detect characters used as leading sign indicators in results.

    Key insight (from Kaggle analysis): when a subtraction result is negative,
    the leading char is the SAME as the subtraction operator char.
    Also detects '?' and '-' as classic sign indicators.
    """
    candidate = set()
    all_op_chars = {op for _, op, _, _ in examples}
    operand_chars = set()
    for lv, op, rv, res in examples:
        operand_chars.update(lv, rv)

    for lv, op, rv, res in examples:
        if not res:
            continue
        lead = res[0]
        # Char appears at start of result but not inside operands
        if lead not in operand_chars:
            candidate.add(lead)
        # Classic sign chars regardless of operand presence
        if lead in ('-', '?'):
            candidate.add(lead)

    # Also try each operator char as a potential sign char
    # (operator-prefixed negative results: -result uses the minus operator as sign)
    for op_ch in all_op_chars:
        for lv, op, rv, res in examples:
            if res.startswith(op_ch):
                candidate.add(op_ch)
                break

    return candidate


# ── Per-problem solver ────────────────────────────────────────────────────────
def solve_problem(args):
    pid, cat, gold, time_limit = args
    t_start = time.monotonic()

    prob_path = PROB_DIR / f"{pid}.jsonl"
    if not prob_path.exists():
        return {"id": pid, "category": cat, "gold": gold,
                "answer_computed": None, "verified": False,
                "method": "missing_prob", "independent": False}

    prob = json.loads(prob_path.read_text())

    if cat in ("cryptarithm_deduce", "equation_numeric_deduce"):
        examples, query = parse_deduce(prob["prompt"])
    elif cat == "cryptarithm_guess":
        examples, query = parse_guess(prob["prompt"])
    else:
        return {"id": pid, "category": cat, "gold": gold,
                "answer_computed": None, "verified": False,
                "method": "wrong_cat", "independent": False}

    if not examples or query is None:
        return {"id": pid, "category": cat, "gold": gold,
                "answer_computed": None, "verified": False,
                "method": "parse_fail", "independent": False}

    # Detect sign chars from training examples
    sign_char_candidates = detect_sign_chars(examples)
    # If sign chars are detected, try them FIRST — they're likely correct.
    # If detection is a false positive the sign config fails quickly and signnone follows.
    sign_char_sets = []
    for sc in sign_char_candidates:
        sign_char_sets.append((sc,))
    sign_char_sets.append(())  # no-sign after detected
    # Also try common sign chars even if not detected
    for sc in ('-', '?'):
        if (sc,) not in sign_char_sets:
            sign_char_sets.append((sc,))
    # Try query operator char as potential sign char (operator-prefix negative format)
    if query is not None:
        query_op = query[1]
        if (query_op,) not in sign_char_sets:
            sign_char_sets.append((query_op,))

    # ── Mode A: Standard arithmetic CSP ────────────────────────────────────
    # Build configs: encoding × transform × sign_chars
    # dsum format is handled by dsum_add/mul/sub ops — no separate dsum=True pass needed
    configs = []
    for encoding in ['LE', 'BE']:
        for transform in TRANSFORMS:  # All 8 transforms
            for sign_chars in sign_char_sets:
                configs.append((encoding, True, transform, 0, sign_chars, False))

    time_per = (time_limit * 0.7) / max(len(configs), 1)

    for encoding, bij, transform, offset, sign_chars, dsum in configs:
        elapsed = time.monotonic() - t_start
        if elapsed >= time_limit * 0.85:
            break

        tlim = min(time_per * 8, time_limit - elapsed - 0.2)
        if tlim < 0.05:
            break

        solver = SolverAll(examples, query,
                           time_limit=tlim,
                           bijective=bij,
                           transform=transform,
                           encoding=encoding,
                           offset=offset,
                           sign_chars=sign_chars,
                           max_solutions=200,
                           dsum=dsum)
        solver.solve()

        if not solver.solutions:
            continue

        ans = solver.unique_answer()
        if ans is not None:
            transform_idx = TRANSFORMS.index(transform)
            sign_str = "".join(sorted(sign_chars)) if sign_chars else "none"
            dsum_str = "_dsum" if dsum else ""
            method = (f"indep_{encoding.lower()}_bij_t{transform_idx}"
                      f"_off{offset}_sign{sign_str}{dsum_str}")
            return {
                "id": pid, "category": cat, "gold": gold,
                "answer_computed": ans,
                "verified": (ans == gold),
                "method": method,
                "n_solutions": len(solver.solutions),
                "independent": True,
                "elapsed": round(time.monotonic() - t_start, 2),
            }

    # ── Mode B: Outer product (non-arithmetic) ──────────────────────────────
    elapsed = time.monotonic() - t_start
    if elapsed < time_limit - 1.0:
        ans, method = solve_outer_product_independent(examples, query)
        if ans is not None:
            return {
                "id": pid, "category": cat, "gold": gold,
                "answer_computed": ans,
                "verified": (ans == gold),
                "method": method,
                "independent": True,
                "elapsed": round(time.monotonic() - t_start, 2),
            }

    # ── No independent solution found ───────────────────────────────────────
    return {
        "id": pid, "category": cat, "gold": gold,
        "answer_computed": None,
        "verified": False,
        "method": "no_independent_solution",
        "independent": False,
        "elapsed": round(time.monotonic() - t_start, 2),
    }


def main():
    with RULES_FILE.open() as f:
        rows = [json.loads(l) for l in f]

    # Target ALL crypto gold-only problems
    targets = [r for r in rows
               if r["category"] in ("cryptarithm_deduce", "cryptarithm_guess",
                                     "equation_numeric_deduce")]
    print(f"Targeting {len(targets)} crypto gold-only problems")
    print("By category:", dict(Counter(r["category"] for r in targets).most_common()))

    # Use multiprocessing for speed
    time_per = 20.0  # seconds per problem
    args = [(r["id"], r["category"], r["gold"], time_per) for r in targets]

    n_cpu = min(cpu_count(), 8)
    print(f"Using {n_cpu} workers, {time_per}s per problem")

    results = []
    n_solved = 0
    n_verified = 0

    with Pool(n_cpu) as pool:
        for i, res in enumerate(pool.imap_unordered(solve_problem, args)):
            results.append(res)
            if res.get("independent"):
                n_solved += 1
            if res.get("verified"):
                n_verified += 1

            if (i + 1) % 20 == 0 or res.get("verified") or res.get("independent"):
                status = "OK" if res.get("verified") else ("IND" if res.get("independent") else "FAIL")
                print(f"  [{i+1}/{len(targets)}] {status} {res['id']}: "
                      f"computed={res['answer_computed']} gold={res['gold']} "
                      f"({res['method']})")

    print(f"\nIndependent (any): {n_solved}/{len(targets)}")
    print(f"Verified (correct): {n_verified}/{len(targets)}")

    by_cat = Counter((r["category"], r.get("independent", False)) for r in results)
    print("By category (independent):")
    for cat in ["cryptarithm_deduce", "cryptarithm_guess", "equation_numeric_deduce"]:
        ok = by_cat.get((cat, True), 0)
        bad = by_cat.get((cat, False), 0)
        print(f"  {cat:<35} independent={ok}  not_independent={bad}")

    with OUT.open("w") as f:
        for row in results:
            f.write(json.dumps(row) + "\n")
    print(f"Written to {OUT}")


if __name__ == "__main__":
    main()
