"""
V6 residual-program discovery.

Goal: for each of the 360 unsolved problems from solver_v5_predictions.jsonl,
enumerate a parameterized DSL and report which program families admit a
consistent digit-mapping across all examples under the assumption that the
SAME program explains every example.

DSL:
    value = combine(L, R) * K + C  (optionally % M)

  L family ∈ {L_int=10*d0+d1, L_swap=10*d1+d0,
              d0, d1, d0+d1, d0*d1, d0^d1, d0|d1, d0&d1,
              max(d0,d1), min(d0,d1)}
  R family ∈ {R_int, R_swap, d3, d4, d3+d4, d3*d4, d3^d4, d3|d4, d3&d4,
              max(d3,d4), min(d3,d4), const 0..9}
  combine ∈ {+, -, *, //, %, ^, &, |, min, max, gcd, lcm, abs_diff,
             left, right}
  K ∈ {1, 2, 3, 5, 10, 11, 100}
  C ∈ {-10..+10}
  M ∈ {0 (no mod), 10, 25, 50, 99, 100, 1000}
  encoding ∈ {direct, op-prefix-on-neg, op-prefix-always, op-suffix-always}

Plus: per-digit families for outputs of length 2 and 3.

Each candidate is tested against the problem's examples via a focused CSP:
"is there a digit-mapping such that the candidate's output matches the
encrypted output for EVERY example?". This treats the candidate as a SINGLE
rule that applies to all op-symbols uniformly (the op-symbol can still appear
in the output via the encoding parameter, but the underlying arithmetic is
identical across examples).

Output: /tmp/v6_residual_hits.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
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


# ----------------------------------------------------------------------------
# DSL building blocks
# ----------------------------------------------------------------------------
def L_eval(kind, d0, d1):
    if kind == "L_int":   return d0 * 10 + d1
    if kind == "L_swap":  return d1 * 10 + d0
    if kind == "d0":      return d0
    if kind == "d1":      return d1
    if kind == "d0+d1":   return d0 + d1
    if kind == "d0*d1":   return d0 * d1
    if kind == "d0^d1":   return d0 ^ d1
    if kind == "d0|d1":   return d0 | d1
    if kind == "d0&d1":   return d0 & d1
    if kind == "max(d0,d1)": return max(d0, d1)
    if kind == "min(d0,d1)": return min(d0, d1)
    raise ValueError(kind)


def R_eval(kind, d3, d4):
    if kind == "R_int":   return d3 * 10 + d4
    if kind == "R_swap":  return d4 * 10 + d3
    if kind == "d3":      return d3
    if kind == "d4":      return d4
    if kind == "d3+d4":   return d3 + d4
    if kind == "d3*d4":   return d3 * d4
    if kind == "d3^d4":   return d3 ^ d4
    if kind == "d3|d4":   return d3 | d4
    if kind == "d3&d4":   return d3 & d4
    if kind == "max(d3,d4)": return max(d3, d4)
    if kind == "min(d3,d4)": return min(d3, d4)
    if kind.startswith("const:"):
        return int(kind.split(":")[1])
    raise ValueError(kind)


def combine_eval(op, a, b):
    if op == "+":   return a + b
    if op == "-":   return a - b
    if op == "*":   return a * b
    if op == "//":  return None if b == 0 else a // b
    if op == "%":   return None if b == 0 else a % b
    if op == "^":   return a ^ b
    if op == "&":   return a & b
    if op == "|":   return a | b
    if op == "min": return min(a, b)
    if op == "max": return max(a, b)
    if op == "gcd": return math.gcd(a, b)
    if op == "lcm":
        if a == 0 or b == 0:
            return 0
        return (a * b) // math.gcd(a, b)
    if op == "abs_diff":
        return abs(a - b)
    if op == "left":
        return a
    if op == "right":
        return b
    raise ValueError(op)


# ----------------------------------------------------------------------------
# Compact program tuple: (Lkind, Rkind, op, K, C, M, encoding)
# encoding ∈ {"direct", "op_prefix_on_neg", "op_prefix_always", "op_suffix_always"}
# ----------------------------------------------------------------------------
def program_eval(program, d0, d1, d3, d4, op_sym):
    """
    Returns either:
      (d_0, d_1, ...) for direct
      (prefix_str, d_0, d_1, ...) for op_prefix_always or op_prefix_on_neg
      (d_0, d_1, ..., suffix_str) for op_suffix_always
    or None on overflow/invalid.
    """
    Lkind, Rkind, op, K, C, M, encoding = program
    try:
        a = L_eval(Lkind, d0, d1)
        b = R_eval(Rkind, d3, d4)
    except Exception:
        return None
    try:
        v = combine_eval(op, a, b)
    except Exception:
        return None
    if v is None:
        return None
    v = v * K + C
    if encoding == "direct":
        if M:
            v = v % M
        return num_to_digits(v)
    if encoding == "op_prefix_on_neg":
        if v < 0:
            mag = -v if not M else (-v) % M
            nd = num_to_digits(mag)
            if nd is None:
                return None
            return (op_sym,) + nd
        if M:
            v = v % M
        return num_to_digits(v)
    if encoding == "op_prefix_always":
        if M:
            v = v % M
        nd = num_to_digits(v)
        if nd is None:
            return None
        return (op_sym,) + nd
    if encoding == "op_suffix_always":
        if M:
            v = v % M
        nd = num_to_digits(v)
        if nd is None:
            return None
        return nd + (op_sym,)
    return None


def program_repr(program):
    Lkind, Rkind, op, K, C, M, enc = program
    s = f"{op}({Lkind},{Rkind})"
    if K != 1:
        s = f"{K}*{s}"
    if C:
        s = f"{s}{'+' if C >= 0 else '-'}{abs(C)}"
    if M:
        s = f"({s})%{M}"
    if enc != "direct":
        s = f"{s}|{enc}"
    return s


# ----------------------------------------------------------------------------
# Per-digit families
# ----------------------------------------------------------------------------
def perdigit_funcs():
    f = {}
    f["d0"] = lambda d0, d1, d3, d4: d0
    f["d1"] = lambda d0, d1, d3, d4: d1
    f["d3"] = lambda d0, d1, d3, d4: d3
    f["d4"] = lambda d0, d1, d3, d4: d4
    f["d0+d3"] = lambda d0, d1, d3, d4: (d0 + d3) % 10
    f["d1+d4"] = lambda d0, d1, d3, d4: (d1 + d4) % 10
    f["d0+d4"] = lambda d0, d1, d3, d4: (d0 + d4) % 10
    f["d1+d3"] = lambda d0, d1, d3, d4: (d1 + d3) % 10
    f["d0*d3"] = lambda d0, d1, d3, d4: (d0 * d3) % 10
    f["d1*d4"] = lambda d0, d1, d3, d4: (d1 * d4) % 10
    f["abs(d0-d3)"] = lambda d0, d1, d3, d4: abs(d0 - d3)
    f["abs(d1-d4)"] = lambda d0, d1, d3, d4: abs(d1 - d4)
    f["max(d0,d3)"] = lambda d0, d1, d3, d4: max(d0, d3)
    f["max(d1,d4)"] = lambda d0, d1, d3, d4: max(d1, d4)
    f["min(d0,d3)"] = lambda d0, d1, d3, d4: min(d0, d3)
    f["min(d1,d4)"] = lambda d0, d1, d3, d4: min(d1, d4)
    f["d0^d3"] = lambda d0, d1, d3, d4: d0 ^ d3
    f["d1^d4"] = lambda d0, d1, d3, d4: d1 ^ d4
    f["d0|d3"] = lambda d0, d1, d3, d4: d0 | d3
    f["d1|d4"] = lambda d0, d1, d3, d4: d1 | d4
    f["d0&d3"] = lambda d0, d1, d3, d4: d0 & d3
    f["d1&d4"] = lambda d0, d1, d3, d4: d1 & d4
    f["d0+d1"] = lambda d0, d1, d3, d4: (d0 + d1) % 10
    f["d3+d4"] = lambda d0, d1, d3, d4: (d3 + d4) % 10
    f["(d0+d3+1)%10"] = lambda d0, d1, d3, d4: (d0 + d3 + 1) % 10
    f["(d1+d4+1)%10"] = lambda d0, d1, d3, d4: (d1 + d4 + 1) % 10
    f["(d0-d3)%10"] = lambda d0, d1, d3, d4: (d0 - d3) % 10
    f["(d1-d4)%10"] = lambda d0, d1, d3, d4: (d1 - d4) % 10
    f["sum%10"] = lambda d0, d1, d3, d4: (d0 + d1 + d3 + d4) % 10
    f["xor_all"] = lambda d0, d1, d3, d4: d0 ^ d1 ^ d3 ^ d4
    return f


PERDIGIT = perdigit_funcs()
PERDIGIT_NAMES = list(PERDIGIT.keys())


def perdigit_eval(fname_tuple, d0, d1, d3, d4):
    """Compute output digits from a tuple of per-digit family names."""
    out = []
    for fn in fname_tuple:
        try:
            v = PERDIGIT[fn](d0, d1, d3, d4)
        except Exception:
            return None
        if v < 0 or v > 9:
            return None
        out.append(v)
    return tuple(out)


# ----------------------------------------------------------------------------
# Program enumeration
# ----------------------------------------------------------------------------
def build_program_pool():
    L_core = ["L_int", "L_swap"]
    R_core = ["R_int", "R_swap"]
    L_digit = ["d0", "d1", "d0+d1", "d0*d1", "d0^d1",
               "d0|d1", "d0&d1", "max(d0,d1)", "min(d0,d1)"]
    R_digit = ["d3", "d4", "d3+d4", "d3*d4", "d3^d4",
               "d3|d4", "d3&d4", "max(d3,d4)", "min(d3,d4)"]
    R_const = [f"const:{c}" for c in range(0, 10)]

    ops_core = ["+", "-", "*", "//", "%", "abs_diff", "min", "max"]
    ops_bit = ["^", "&", "|"]
    ops_extra = ["gcd", "lcm", "left", "right"]

    pool = []

    for L in L_core:
        for R in R_core:
            for op in ops_core + ops_bit + ops_extra:
                pool.append(((L, R, op, 1, 0, 0, "direct"), "tierA_core"))

    for L in L_core:
        for R in R_core:
            for op in ops_core + ops_bit:
                for C in [-2, -1, 1, 2, 3, 5, -5, 10, -10]:
                    pool.append(((L, R, op, 1, C, 0, "direct"), "tierB_offset"))

    for L in L_core:
        for R in R_core:
            for op in ops_core + ops_bit:
                for M in [10, 25, 50, 99, 100, 1000]:
                    pool.append(((L, R, op, 1, 0, M, "direct"), "tierC_mod"))

    for L in L_core:
        for R in R_core:
            for op in ops_core + ops_bit:
                for K in [2, 3, 5, 10, 11, 100]:
                    pool.append(((L, R, op, K, 0, 0, "direct"), "tierD_K"))

    for L in L_core:
        for R in R_core:
            for op in ops_core + ops_bit:
                for enc in ["op_prefix_on_neg", "op_prefix_always", "op_suffix_always"]:
                    pool.append(((L, R, op, 1, 0, 0, enc), f"tierE_{enc}"))

    for L in L_digit:
        for R in R_digit:
            for op in ops_core + ops_bit:
                pool.append(((L, R, op, 1, 0, 0, "direct"), "tierF_digitops"))

    for L in L_core:
        for R in R_const:
            for op in ["+", "-", "*", "%", "//", "^", "&", "|"]:
                pool.append(((L, R, op, 1, 0, 0, "direct"), "tierG_constR"))

    for L in L_core:
        for R in R_core:
            for op in ["+", "-", "*", "abs_diff"]:
                for K in [2, 3]:
                    for C in [-1, 1]:
                        pool.append(((L, R, op, K, C, 0, "direct"), "tierH_K_C"))

    seen = set()
    final = []
    for p, fam in pool:
        if p in seen:
            continue
        seen.add(p)
        final.append((p, fam))
    return final


def build_perdigit_pool():
    fnames_pair = [
        "d0", "d1", "d3", "d4",
        "d0+d3", "d1+d4", "d0+d4", "d1+d3",
        "d0*d3", "d1*d4", "abs(d0-d3)", "abs(d1-d4)",
        "max(d0,d3)", "max(d1,d4)", "min(d0,d3)", "min(d1,d4)",
        "d0^d3", "d1^d4", "d0|d3", "d1|d4", "d0&d3", "d1&d4",
        "d0+d1", "d3+d4", "sum%10", "xor_all",
        "(d0+d3+1)%10", "(d1+d4+1)%10",
        "(d0-d3)%10", "(d1-d4)%10",
    ]
    pool = []
    for f1 in fnames_pair:
        for f2 in fnames_pair:
            pool.append((2, (f1, f2), "perdigit_len2"))

    outer = ["d0", "d1", "d3", "d4",
             "d0+d3", "d1+d4", "abs(d0-d3)", "abs(d1-d4)",
             "max(d0,d3)", "max(d1,d4)", "min(d0,d3)", "min(d1,d4)",
             "d0^d3", "d1^d4", "sum%10", "xor_all",
             "(d0+d3+1)%10", "(d1+d4+1)%10"]
    for f1 in outer:
        for f2 in outer:
            for f3 in outer:
                pool.append((3, (f1, f2, f3), "perdigit_len3"))
    return pool


PROGRAM_POOL = build_program_pool()
PERDIGIT_POOL = build_perdigit_pool()


# ----------------------------------------------------------------------------
# Focused CSP: does `evaluator(d0,d1,d3,d4,op_sym)` produce the right rsyms
# for ALL examples under SOME digit-mapping (each cipher symbol -> unique digit)?
#
# Two flavors:
#   ProgramCSP  — uses program_eval(...)
#   PerDigitCSP — uses perdigit_eval(...) for a fixed-length output
# ----------------------------------------------------------------------------
class TimeBudgetExceeded(Exception):
    pass


def _check_deadline(state):
    state[1] += 1
    if state[1] & 0x1FFF == 0:  # every 8192 iterations
        if state[0] is not None and time.time() > state[0]:
            raise TimeBudgetExceeded()


def csp_program(examples, program, deadline):
    """
    Try to find a digit-mapping (each cipher symbol -> unique digit 0..9)
    such that for every example the program output matches rsyms.
    Returns True if any consistent mapping exists.
    """
    state = [deadline, 0]
    mapping = {}
    used = set()

    def vals(sym):
        if sym in mapping:
            return (mapping[sym],)
        return [d for d in range(10) if d not in used]

    def assign(sym, dig):
        if sym in mapping:
            return False if mapping[sym] == dig else None
        if dig in used:
            return None
        mapping[sym] = dig
        used.add(dig)
        return True

    def undo(sym, was_new):
        if was_new is True:
            used.discard(mapping[sym])
            del mapping[sym]

    enc = program[6]
    is_prefix_enc = enc in ("op_prefix_on_neg", "op_prefix_always")
    is_suffix_enc = enc == "op_suffix_always"

    def step(idx):
        try:
            _check_deadline(state)
        except TimeBudgetExceeded:
            raise
        if idx == len(examples):
            return True
        s0, s1, op_sym, s3, s4, rsyms = examples[idx]
        rlen = len(rsyms)
        for d0 in vals(s0):
            n0 = assign(s0, d0)
            if n0 is None:
                continue
            for d1 in vals(s1):
                n1 = assign(s1, d1)
                if n1 is None:
                    continue
                for d3 in vals(s3):
                    n3 = assign(s3, d3)
                    if n3 is None:
                        continue
                    for d4 in vals(s4):
                        n4 = assign(s4, d4)
                        if n4 is None:
                            continue

                        r = program_eval(program, d0, d1, d3, d4, op_sym)
                        if r is None:
                            undo(s4, n4)
                            continue

                        # Determine prefix/suffix
                        prefix_sym = None
                        suffix_sym = None
                        if r and isinstance(r[0], str):
                            prefix_sym = r[0]
                            digits = r[1:]
                        elif r and isinstance(r[-1], str):
                            suffix_sym = r[-1]
                            digits = r[:-1]
                        else:
                            digits = r

                        need = len(digits) + (1 if prefix_sym is not None else 0) + (1 if suffix_sym is not None else 0)
                        if need != rlen:
                            undo(s4, n4)
                            continue

                        if prefix_sym is not None:
                            if rsyms[0] != prefix_sym:
                                undo(s4, n4)
                                continue
                            out_syms = rsyms[1:]
                        elif suffix_sym is not None:
                            if rsyms[-1] != suffix_sym:
                                undo(s4, n4)
                                continue
                            out_syms = rsyms[:-1]
                        else:
                            out_syms = rsyms

                        ok = True
                        assigns = []
                        for j, d in enumerate(digits):
                            rs = out_syms[j]
                            ns = assign(rs, d)
                            if ns is None:
                                ok = False
                                break
                            assigns.append((rs, ns))
                        if ok:
                            if step(idx + 1):
                                # Don't unwind — return True immediately.
                                # Unwinding here is unnecessary; caller doesn't reuse.
                                return True
                        for rs, ns in reversed(assigns):
                            undo(rs, ns)

                        undo(s4, n4)
                    undo(s3, n3)
                undo(s1, n1)
            undo(s0, n0)
        return False

    try:
        return step(0)
    except TimeBudgetExceeded:
        return False


def csp_perdigit(examples, out_len, fname_tuple, deadline):
    """Same as csp_program but uses perdigit_eval for fixed-length outputs."""
    state = [deadline, 0]
    mapping = {}
    used = set()

    # Quick reject: skip if any example has a different output length.
    for ex in examples:
        if len(ex[5]) != out_len:
            return False

    def vals(sym):
        if sym in mapping:
            return (mapping[sym],)
        return [d for d in range(10) if d not in used]

    def assign(sym, dig):
        if sym in mapping:
            return False if mapping[sym] == dig else None
        if dig in used:
            return None
        mapping[sym] = dig
        used.add(dig)
        return True

    def undo(sym, was_new):
        if was_new is True:
            used.discard(mapping[sym])
            del mapping[sym]

    def step(idx):
        _check_deadline(state)
        if idx == len(examples):
            return True
        s0, s1, _, s3, s4, rsyms = examples[idx]
        for d0 in vals(s0):
            n0 = assign(s0, d0)
            if n0 is None:
                continue
            for d1 in vals(s1):
                n1 = assign(s1, d1)
                if n1 is None:
                    continue
                for d3 in vals(s3):
                    n3 = assign(s3, d3)
                    if n3 is None:
                        continue
                    for d4 in vals(s4):
                        n4 = assign(s4, d4)
                        if n4 is None:
                            continue

                        digits = perdigit_eval(fname_tuple, d0, d1, d3, d4)
                        if digits is None:
                            undo(s4, n4)
                            continue

                        ok = True
                        assigns = []
                        for j, d in enumerate(digits):
                            rs = rsyms[j]
                            ns = assign(rs, d)
                            if ns is None:
                                ok = False
                                break
                            assigns.append((rs, ns))
                        if ok:
                            if step(idx + 1):
                                return True
                        for rs, ns in reversed(assigns):
                            undo(rs, ns)

                        undo(s4, n4)
                    undo(s3, n3)
                undo(s1, n1)
            undo(s0, n0)
        return False

    try:
        return step(0)
    except TimeBudgetExceeded:
        return False


# ----------------------------------------------------------------------------
# Problem loader
# ----------------------------------------------------------------------------
def _parse_problem(prob):
    examples = []
    for e in prob["examples"]:
        inp = e["input_value"]
        out = e["output_value"]
        if len(inp) != 5:
            return None
        examples.append((inp[0], inp[1], inp[2], inp[3], inp[4], tuple(out)))
    return examples


# ----------------------------------------------------------------------------
# Quick precheck: for each candidate, check it against the FIRST example.
# If no digit-assignment (10*9*8*7 = 5040 for distinct symbols, less when
# shared) produces an output of the right length/prefix shape, skip the
# candidate entirely. Saves a lot of time on huge enumerations.
# ----------------------------------------------------------------------------
def _quick_program_compat(examples, program):
    """
    Returns True if for at least one example there EXISTS a digit-assignment
    of (d0,d1,d3,d4) to distinct digits such that program output has the
    right length and prefix/suffix shape. False = definitely doesn't fit.
    """
    enc = program[6]
    for ex in examples:
        s0, s1, op_sym, s3, s4, rsyms = ex
        rlen = len(rsyms)
        # If prefix-encoding, rsyms[0] must equal op_sym (always).
        if enc == "op_prefix_always":
            if rsyms[0] != op_sym:
                continue  # this example bad, but others may be ok? No—prefix_always means ALL examples must satisfy. Return False.
                # Actually skip this example, but if any example fails this is global False.
            # We need ALL examples to satisfy prefix shape under op_prefix_always.
        if enc == "op_suffix_always":
            if rsyms[-1] != op_sym:
                pass

        # Compute output for ALL distinct-digit assignments. That's
        # at most 10*9*8*7 = 5040 — too many. Instead approximate: try the
        # canonical assignment (d0,d1,d3,d4) = (1,2,3,4) and (5,6,7,8), and
        # see if any produces the right length. This is heuristic; we may
        # skip valid candidates if their output length depends on specific
        # digit values. To stay safe, only use length=ANY for fixed-length
        # outputs (perdigit). For variable-length (program_eval) we skip
        # this precheck.
        return True
    # If we examined no examples (impossible), conservative True.
    return True


# Actually disable the precheck — we already have deadlines.


# ----------------------------------------------------------------------------
# Worker
# ----------------------------------------------------------------------------
def process_problem(args):
    prob_id, prob_path, budget_s = args
    t0 = time.time()
    prob = json.loads(Path(prob_path).read_text())
    examples = _parse_problem(prob)
    if examples is None:
        return prob_id, {"fits": [], "n_fits": 0, "elapsed": 0,
                         "skipped": True, "reason": "bad-input"}

    deadline_global = t0 + budget_s
    fits = []
    target_max_hits = 80

    # Stage 1: program pool. Per-candidate budget: total / n_candidates.
    n_prog = len(PROGRAM_POOL)
    n_pd = len(PERDIGIT_POOL)
    # Split budget 60/40 between program / per-digit.
    prog_total = budget_s * 0.6
    pd_total = budget_s * 0.4
    prog_budget = max(0.005, prog_total / n_prog)
    pd_budget = max(0.005, pd_total / n_pd)

    for prog, fam in PROGRAM_POOL:
        if time.time() > deadline_global:
            break
        if len(fits) >= target_max_hits:
            break
        deadline_p = min(time.time() + prog_budget, deadline_global)
        try:
            ok = csp_program(examples, prog, deadline_p)
        except Exception:
            ok = False
        if ok:
            fits.append({"program": program_repr(prog), "family": fam,
                         "raw": list(prog)})

    for out_len, fnames, fam in PERDIGIT_POOL:
        if time.time() > deadline_global:
            break
        if len(fits) >= target_max_hits:
            break
        # Quick reject if output length doesn't match across all examples
        if any(len(ex[5]) != out_len for ex in examples):
            continue
        deadline_p = min(time.time() + pd_budget, deadline_global)
        try:
            ok = csp_perdigit(examples, out_len, fnames, deadline_p)
        except Exception:
            ok = False
        if ok:
            fits.append({"program": f"perdigit{out_len}:({','.join(fnames)})",
                         "family": fam, "raw": ["perdigit", out_len, list(fnames)]})

    elapsed = time.time() - t0
    return prob_id, {
        "fits": fits,
        "n_fits": len(fits),
        "elapsed": elapsed,
        "skipped": elapsed > budget_s and not fits,
        "n_candidates": n_prog + n_pd,
    }


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v5", default="/home/kd/Desktop/proj/kaggle/nemotron_data/crypto_solver/solver_v5_predictions.jsonl")
    ap.add_argument("--problems_dir", default="/home/kd/Desktop/proj/kaggle/nemotron/dataset/huikang-upstream/problems")
    ap.add_argument("--output", default="/tmp/v6_residual_hits.json")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 8)
    ap.add_argument("--budget", type=int, default=90)
    ap.add_argument("--max_problems", type=int, default=0)
    args = ap.parse_args()

    v5 = [json.loads(l) for l in open(args.v5)]
    null_ids = [r["id"] for r in v5 if r["prediction"] is None]
    if args.max_problems:
        null_ids = null_ids[:args.max_problems]
    print(f"V6 discovery: {len(null_ids)} unsolved problems, {args.workers} workers, "
          f"{args.budget}s/problem, {len(PROGRAM_POOL)} programs + {len(PERDIGIT_POOL)} per-digit",
          flush=True)

    tasks = []
    for pid in null_ids:
        ppath = Path(args.problems_dir) / f"{pid}.jsonl"
        if not ppath.exists():
            print(f"  missing: {pid}", flush=True)
            continue
        tasks.append((pid, str(ppath), args.budget))
    print(f"Queued {len(tasks)} tasks", flush=True)

    results = {}
    t0 = time.time()
    family_counts = Counter()
    program_counts = Counter()
    problems_with_any_fit = 0

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(process_problem, t) for t in tasks]
        done = 0
        for fut in as_completed(futures):
            pid, res = fut.result()
            results[pid] = res
            done += 1
            if res["fits"]:
                problems_with_any_fit += 1
                seen_fams = set()
                for f in res["fits"]:
                    program_counts[f["program"]] += 1
                    if f["family"] not in seen_fams:
                        family_counts[f["family"]] += 1
                        seen_fams.add(f["family"])
            if done % 20 == 0 or done == len(tasks):
                elapsed = time.time() - t0
                rate = done / max(elapsed, 0.01)
                eta = (len(tasks) - done) / max(rate, 0.001)
                print(f"[{done}/{len(tasks)}] el={elapsed:.0f}s rate={rate:.2f}/s "
                      f"eta={eta:.0f}s hits={problems_with_any_fit}", flush=True)
                with open(args.output, "w") as f:
                    json.dump(results, f)

    with open(args.output, "w") as f:
        json.dump(results, f, indent=1)

    print("\n=== V6 Discovery Summary ===")
    print(f"Total unsolved problems: {len(null_ids)}")
    print(f"Problems with >=1 fit:   {problems_with_any_fit}")
    print(f"Problems with 0 fits:    {len(null_ids) - problems_with_any_fit}")
    print(f"Total runtime: {time.time() - t0:.1f}s")

    print("\n=== Hits by family (problem-level, dedup'd within problem) ===")
    for fam, c in family_counts.most_common():
        print(f"  {fam:<30} {c}")

    print("\n=== Top 30 programs (by problem-level hit count) ===")
    for p, c in program_counts.most_common(30):
        print(f"  {c:>3}  {p}")

    tiers_order = ["tierA_core",
                   "tierB_offset", "tierC_mod", "tierD_K",
                   "tierE_op_prefix_on_neg", "tierE_op_prefix_always",
                   "tierE_op_suffix_always", "tierF_digitops",
                   "tierG_constR", "tierH_K_C",
                   "perdigit_len2", "perdigit_len3"]
    covered = set()
    print("\n=== Marginal coverage by tier ===")
    for tier in tiers_order:
        new_covered = []
        for pid, res in results.items():
            if pid in covered:
                continue
            if any(f["family"] == tier for f in res["fits"]):
                new_covered.append(pid)
        for pid in new_covered:
            covered.add(pid)
        print(f"  {tier:<30} +{len(new_covered):>3}  (cumulative: {len(covered)})")

    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
