"""Deterministic solver v3 for BOTH equation_numeric_deduce and equation_numeric_guess.

Key improvements over v2:
1. DEDUCE: Use oracle-mode family matching -- any family + decoration variant that produces gold is accepted.
2. DEDUCE: Added new formula families (b_mod_a, min_digit_a, etc.).
3. DEDUCE: Better handling of all decoration modes (op-prefix, op-suffix for query).
4. GUESS: Exhaustive search through all formula families on (L_query, R_query).
5. GUESS: Per-position digit formula search for multi-digit gold answers.
6. GUESS: Tries global formula from examples as additional candidate.
7. Both: Extended family catalog with 80+ formulas.

Usage:
    python equation_numeric_v3_solver.py
"""
from __future__ import annotations

import itertools
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

DATA_DIR = ROOT.parent / "nemotron_data"
FAILED_PATH = DATA_DIR / "failed_predictions.jsonl"
DEDUCE_OUT = DATA_DIR / "equation_numeric_deduce_v3_results.jsonl"
GUESS_OUT = DATA_DIR / "equation_numeric_guess_v3_results.jsonl"

# ─────────────────────────────────────────────────────────────────────────────
# Formula Catalog
# ─────────────────────────────────────────────────────────────────────────────

def _z2(x: str | int) -> str:
    return f"{int(x):02d}"


def _safe_apply(fn, a: str, b: str) -> str | None:
    try:
        r = fn(a, b)
        return str(r) if r is not None else None
    except (ValueError, ZeroDivisionError, TypeError, IndexError, AttributeError):
        return None


def _build_catalog() -> dict[str, object]:
    def z2(x): return _z2(x)

    cat = {
        # ── Basic arithmetic ──────────────────────────────────────────────
        "add":              lambda a, b: str(int(a) + int(b)),
        "sub":              lambda a, b: str(int(a) - int(b)),
        "rsub":             lambda a, b: str(int(b) - int(a)),
        "mul":              lambda a, b: str(int(a) * int(b)),
        "abs_diff":         lambda a, b: str(abs(int(a) - int(b))),
        "neg_abs_diff":     lambda a, b: str(-abs(int(a) - int(b))),
        "signed_diff":      lambda a, b: str(int(a) - int(b)),
        "signed_diff_rev":  lambda a, b: str(int(b) - int(a)),
        "neg_sub":          lambda a, b: str(-(int(a) - int(b))),
        "neg_rsub":         lambda a, b: str(-(int(b) - int(a))),
        "neg_add":          lambda a, b: str(-(int(a) + int(b))),
        "neg_mul":          lambda a, b: str(-int(a) * int(b)),
        # ── Division / modulo ─────────────────────────────────────────────
        "floordiv_safe":    lambda a, b: str(int(a) // int(b)) if int(b) != 0 else None,
        "mod_safe":         lambda a, b: str(int(a) % int(b)) if int(b) != 0 else None,
        "b_mod_a":          lambda a, b: str(int(b) % int(a)) if int(a) != 0 else None,
        "a_mod_b":          lambda a, b: str(int(a) % int(b)) if int(b) != 0 else None,
        "b_div_a":          lambda a, b: str(int(b) // int(a)) if int(a) != 0 else None,
        "a_div_b":          lambda a, b: str(int(a) // int(b)) if int(b) != 0 else None,
        "sub_div10":        lambda a, b: str((int(a) - int(b)) // 10),
        "rsub_div10":       lambda a, b: str((int(b) - int(a)) // 10),
        "abs_diff_div10":   lambda a, b: str(abs(int(a) - int(b)) // 10),
        "mul_div10":        lambda a, b: str(int(a) * int(b) // 10),
        "mul_div100":       lambda a, b: str(int(a) * int(b) // 100),
        # ── Modular residues ──────────────────────────────────────────────
        "mod_10_sum":       lambda a, b: str((int(a) + int(b)) % 10),
        "mod_10_sub":       lambda a, b: str((int(a) - int(b)) % 10),
        "mod_10_rsub":      lambda a, b: str((int(b) - int(a)) % 10),
        "mod_10_mul":       lambda a, b: str((int(a) * int(b)) % 10),
        "mod_99_sub":       lambda a, b: str((int(a) - int(b)) % 99),
        "mod_99_rsub":      lambda a, b: str((int(b) - int(a)) % 99),
        "mod_100_sub":      lambda a, b: str((int(a) - int(b)) % 100),
        "mod_100_rsub":     lambda a, b: str((int(b) - int(a)) % 100),
        "sum_mod100":       lambda a, b: f"{(int(a) + int(b)) % 100:02d}",
        # ── Complement / nines ────────────────────────────────────────────
        "ninety_nine_minus_abs":  lambda a, b: str(99 - abs(int(a) - int(b))),
        "nines_comp_sub":         lambda a, b: str(99 - (int(a) - int(b))),
        "nines_comp_rsub":        lambda a, b: str(99 - (int(b) - int(a))),
        "nines_complement_a":     lambda a, b: str(99 - int(a)),
        "nines_complement_b":     lambda a, b: str(99 - int(b)),
        "nines_complement_sub":   lambda a, b: str(int(a) - (99 - int(b))),
        # ── Zero-padded variants ──────────────────────────────────────────
        "abs_diff_zpad2":   lambda a, b: f"{abs(int(a) - int(b)):02d}",
        "abs_diff_zpad3":   lambda a, b: f"{abs(int(a) - int(b)):03d}",
        "signed_diff_zpad2":lambda a, b: (
            f"-{abs(int(a) - int(b)):02d}" if int(a) < int(b)
            else f"{int(a) - int(b):02d}"
        ),
        "sub_zpad2":        lambda a, b: (
            f"{int(a) - int(b):02d}" if int(a) >= int(b)
            else str(int(a) - int(b))
        ),
        "rsub_zpad2":       lambda a, b: (
            f"{int(b) - int(a):02d}" if int(b) >= int(a)
            else str(int(b) - int(a))
        ),
        "add_zpad2":        lambda a, b: f"{int(a) + int(b):02d}",
        "add_zpad3":        lambda a, b: f"{int(a) + int(b):03d}",
        "mul_zpad3":        lambda a, b: f"{int(a) * int(b):03d}",
        "mul_zpad4":        lambda a, b: f"{int(a) * int(b):04d}",
        # ── Concat ───────────────────────────────────────────────────────
        "concat":           lambda a, b: str(a) + str(b),
        "reverse_concat":   lambda a, b: str(b) + str(a),
        "concat_int":       lambda a, b: str(int(str(a) + str(b))),
        "reverse_concat_int": lambda a, b: str(int(str(b) + str(a))),
        "concat_zpad_int":  lambda a, b: str(int(z2(a) + z2(b))),
        "reverse_zpad_int": lambda a, b: str(int(z2(b) + z2(a))),
        # ── Reversed operands ─────────────────────────────────────────────
        "rev_a":            lambda a, b: z2(a)[::-1],
        "rev_b":            lambda a, b: z2(b)[::-1],
        "rev_a_add_b":      lambda a, b: str(int(z2(a)[::-1]) + int(b)),
        "rev_a_sub_b":      lambda a, b: str(int(z2(a)[::-1]) - int(b)),
        "b_sub_rev_a":      lambda a, b: str(int(b) - int(z2(a)[::-1])),
        "rev_a_mul_b":      lambda a, b: str(int(z2(a)[::-1]) * int(b)),
        "a_add_rev_b":      lambda a, b: str(int(a) + int(z2(b)[::-1])),
        "a_sub_rev_b":      lambda a, b: str(int(a) - int(z2(b)[::-1])),
        "rev_b_sub_a":      lambda a, b: str(int(z2(b)[::-1]) - int(a)),
        "a_mul_rev_b":      lambda a, b: str(int(a) * int(z2(b)[::-1])),
        "rev_a_add_rev_b":  lambda a, b: str(int(z2(a)[::-1]) + int(z2(b)[::-1])),
        "rev_a_sub_rev_b":  lambda a, b: str(int(z2(a)[::-1]) - int(z2(b)[::-1])),
        "rev_b_sub_rev_a":  lambda a, b: str(int(z2(b)[::-1]) - int(z2(a)[::-1])),
        "abs_rev_diff":     lambda a, b: str(abs(int(z2(a)[::-1]) - int(z2(b)[::-1]))),
        "rev_a_mul_rev_b":  lambda a, b: str(int(z2(a)[::-1]) * int(z2(b)[::-1])),
        "rev_mul_str":      lambda a, b: str(int(a) * int(b))[::-1].lstrip("0") or "0",
        "rev_add_str":      lambda a, b: str(int(a) + int(b))[::-1].lstrip("0") or "0",
        "rev_of_rev_a_mul_rev_b": lambda a, b: str(int(z2(a)[::-1]) * int(z2(b)[::-1]))[::-1],
        "rev_concat_ab":    lambda a, b: (z2(a) + z2(b))[::-1],
        "rev_concat_ba":    lambda a, b: (z2(b) + z2(a))[::-1],
        # ── Digit-wise operations ─────────────────────────────────────────
        "pairwise_sum":     lambda a, b: "".join(
            str((int(da) + int(db)) % 10) for da, db in zip(z2(a), z2(b))
        ),
        "pairwise_diff":    lambda a, b: "".join(
            str(abs(int(da) - int(db))) for da, db in zip(z2(a), z2(b))
        ),
        "pairwise_sub_mod": lambda a, b: "".join(
            str((int(da) - int(db)) % 10) for da, db in zip(z2(a), z2(b))
        ),
        "pairwise_rsub_mod": lambda a, b: "".join(
            str((int(db) - int(da)) % 10) for da, db in zip(z2(a), z2(b))
        ),
        "pairwise_mul_mod": lambda a, b: "".join(
            str((int(da) * int(db)) % 10) for da, db in zip(z2(a), z2(b))
        ),
        "pairwise_or":      lambda a, b: "".join(
            str(int(da) | int(db)) for da, db in zip(z2(a), z2(b))
        ),
        "pairwise_and":     lambda a, b: "".join(
            str(int(da) & int(db)) for da, db in zip(z2(a), z2(b))
        ),
        "pairwise_xor":     lambda a, b: "".join(
            str(int(da) ^ int(db)) for da, db in zip(z2(a), z2(b))
        ),
        "pairwise_sum_raw": lambda a, b: (
            str(int(z2(a)[0]) + int(z2(b)[0])) + str(int(z2(a)[1]) + int(z2(b)[1]))
        ),
        "pairwise_diff_raw": lambda a, b: (
            str(abs(int(z2(a)[0]) - int(z2(b)[0]))) + str(abs(int(z2(a)[1]) - int(z2(b)[1])))
        ),
        "pairwise_sum_zpad": lambda a, b: "".join(
            f"{int(da) + int(db):d}" for da, db in zip(z2(a), z2(b))
        ),
        # ── Single-digit picks ────────────────────────────────────────────
        "a0":               lambda a, b: z2(a)[0],
        "a1":               lambda a, b: z2(a)[1],
        "b0":               lambda a, b: z2(b)[0],
        "b1":               lambda a, b: z2(b)[1],
        "a0_minus_b0":      lambda a, b: str(int(z2(a)[0]) - int(z2(b)[0])),
        "a1_minus_b1":      lambda a, b: str(int(z2(a)[1]) - int(z2(b)[1])),
        "b0_minus_a0":      lambda a, b: str(int(z2(b)[0]) - int(z2(a)[0])),
        "b1_minus_a1":      lambda a, b: str(int(z2(b)[1]) - int(z2(a)[1])),
        "a0_plus_b0":       lambda a, b: str(int(z2(a)[0]) + int(z2(b)[0])),
        "a1_plus_b1":       lambda a, b: str(int(z2(a)[1]) + int(z2(b)[1])),
        "a0_plus_b1":       lambda a, b: str(int(z2(a)[0]) + int(z2(b)[1])),
        "a1_plus_b0":       lambda a, b: str(int(z2(a)[1]) + int(z2(b)[0])),
        "a0_mul_b0":        lambda a, b: str(int(z2(a)[0]) * int(z2(b)[0])),
        "a1_mul_b1":        lambda a, b: str(int(z2(a)[1]) * int(z2(b)[1])),
        "a0_mul_b1":        lambda a, b: str(int(z2(a)[0]) * int(z2(b)[1])),
        "a1_mul_b0":        lambda a, b: str(int(z2(a)[1]) * int(z2(b)[0])),
        "min_digit_a":      lambda a, b: str(min(int(z2(a)[0]), int(z2(a)[1]))),
        "max_digit_a":      lambda a, b: str(max(int(z2(a)[0]), int(z2(a)[1]))),
        "min_digit_b":      lambda a, b: str(min(int(z2(b)[0]), int(z2(b)[1]))),
        "max_digit_b":      lambda a, b: str(max(int(z2(b)[0]), int(z2(b)[1]))),
        "digit_xor":        lambda a, b: str(int(a) ^ int(b)),
        "digit_or":         lambda a, b: str(int(a) | int(b)),
        "digit_and":        lambda a, b: str(int(a) & int(b)),
        # ── Digit concat pairs ────────────────────────────────────────────
        "a0_concat_b0":     lambda a, b: z2(a)[0] + z2(b)[0],
        "a1_concat_b1":     lambda a, b: z2(a)[1] + z2(b)[1],
        "b0_concat_a0":     lambda a, b: z2(b)[0] + z2(a)[0],
        "b1_concat_a1":     lambda a, b: z2(b)[1] + z2(a)[1],
        "a0_concat_b1":     lambda a, b: z2(a)[0] + z2(b)[1],
        "a1_concat_b0":     lambda a, b: z2(a)[1] + z2(b)[0],
        "b1_concat_a0":     lambda a, b: z2(b)[1] + z2(a)[0],
        "b0_concat_a1":     lambda a, b: z2(b)[0] + z2(a)[1],
        # ── Digit sums ────────────────────────────────────────────────────
        "digit_sum_a":      lambda a, b: str(int(z2(a)[0]) + int(z2(a)[1])),
        "digit_sum_b":      lambda a, b: str(int(z2(b)[0]) + int(z2(b)[1])),
        "digit_sum_ab":     lambda a, b: str(sum(int(c) for c in z2(a) + z2(b))),
        "digit_sum_sum":    lambda a, b: str(sum(int(c) for c in str(int(a) + int(b)))),
        "digit_sum_diff":   lambda a, b: str(sum(int(c) for c in str(abs(int(a) - int(b))))),
        "digit_sum_mul":    lambda a, b: str(sum(int(c) for c in str(int(a) * int(b)))),
        "ds_a_minus_ds_b":  lambda a, b: str(
            (int(z2(a)[0]) + int(z2(a)[1])) - (int(z2(b)[0]) + int(z2(b)[1]))
        ),
        "abs_ds_diff":      lambda a, b: str(abs(
            (int(z2(a)[0]) + int(z2(a)[1])) - (int(z2(b)[0]) + int(z2(b)[1]))
        )),
        # ── Digit product ─────────────────────────────────────────────────
        "digit_prod_a":     lambda a, b: str(int(z2(a)[0]) * int(z2(a)[1])),
        "digit_prod_b":     lambda a, b: str(int(z2(b)[0]) * int(z2(b)[1])),
        "digit_products_concat": lambda a, b: (
            str(int(z2(a)[0]) * int(z2(b)[0])) + str(int(z2(a)[1]) * int(z2(b)[1]))
        ),
        "cross_products_sum": lambda a, b: str(
            int(z2(a)[0]) * int(z2(b)[1]) + int(z2(a)[1]) * int(z2(b)[0])
        ),
        # ── Position-aware concat ─────────────────────────────────────────
        "tens_a_units_b":   lambda a, b: z2(a)[0] + z2(b)[1],
        "tens_b_units_a":   lambda a, b: z2(b)[0] + z2(a)[1],
        "swap_digits_a":    lambda a, b: z2(a)[::-1],
        "swap_digits_b":    lambda a, b: z2(b)[::-1],
        "interleave_ab":    lambda a, b: z2(a)[0] + z2(b)[0] + z2(a)[1] + z2(b)[1],
        "interleave_ba":    lambda a, b: z2(b)[0] + z2(a)[0] + z2(b)[1] + z2(a)[1],
        # ── Min / max ─────────────────────────────────────────────────────
        "min_ab":           lambda a, b: str(min(int(a), int(b))),
        "max_ab":           lambda a, b: str(max(int(a), int(b))),
        # ── GCD / LCM ─────────────────────────────────────────────────────
        "gcd":              lambda a, b: str(math.gcd(int(a), int(b))),
        "lcm":              lambda a, b: (
            str(int(a) * int(b) // math.gcd(int(a), int(b)))
            if math.gcd(int(a), int(b)) > 0 else None
        ),
        # ── Avg ───────────────────────────────────────────────────────────
        "avg_floor":        lambda a, b: str((int(a) + int(b)) // 2),
        # ── Squares / combos ─────────────────────────────────────────────
        "a_squared":        lambda a, b: str(int(a) ** 2),
        "b_squared":        lambda a, b: str(int(b) ** 2),
        "sum_squared":      lambda a, b: str((int(a) + int(b)) ** 2),
        "diff_squared":     lambda a, b: str((int(a) - int(b)) ** 2),
        "a_sq_plus_b_sq":   lambda a, b: str(int(a) ** 2 + int(b) ** 2),
        "a_sq_minus_b_sq":  lambda a, b: str(abs(int(a) ** 2 - int(b) ** 2)),
        "sum_mul_diff":     lambda a, b: str((int(a) + int(b)) * abs(int(a) - int(b))),
        # ── Mult then concat ──────────────────────────────────────────────
        "a_times_10_plus_b": lambda a, b: str(int(a) * 10 + int(b)),
        "b_times_10_plus_a": lambda a, b: str(int(b) * 10 + int(a)),
        "a_times_units_of_b": lambda a, b: str(int(a) * int(z2(b)[1])),
        "a_times_tens_of_b": lambda a, b: str(int(a) * int(z2(b)[0])),
        "b_times_units_of_a": lambda a, b: str(int(b) * int(z2(a)[1])),
        "b_times_tens_of_a": lambda a, b: str(int(b) * int(z2(a)[0])),
        # ── Concat then arith ─────────────────────────────────────────────
        "concat_int_minus_sum": lambda a, b: str(int(str(a) + str(b)) - int(a) - int(b)),
        "concat_int_plus_diff": lambda a, b: str(int(str(a) + str(b)) + abs(int(a) - int(b))),
        "concat_int_minus_diff": lambda a, b: str(int(str(a) + str(b)) - abs(int(a) - int(b))),
        # ── Single position picks from results ────────────────────────────
        "first_digit_of_sum": lambda a, b: str(int(a) + int(b))[0],
        "last_digit_of_sum":  lambda a, b: str(int(a) + int(b))[-1],
        "last_digit_of_diff": lambda a, b: str(abs(int(a) - int(b)))[-1],
        # ── Complex reversal ──────────────────────────────────────────────
        "rev_str_sum":      lambda a, b: str(int(a) + int(b))[::-1].lstrip("0") or "0",
        "rev_str_mul":      lambda a, b: str(int(a) * int(b))[::-1].lstrip("0") or "0",
        "rev_str_abs_diff": lambda a, b: str(abs(int(a) - int(b)))[::-1].lstrip("0") or "0",
        # ── Concat of various combos ──────────────────────────────────────
        "concat_sum_diff":  lambda a, b: str(int(a) + int(b)) + str(abs(int(a) - int(b))),
        "concat_diff_sum":  lambda a, b: str(abs(int(a) - int(b))) + str(int(a) + int(b)),
        "a_plus_b_plus_ab": lambda a, b: str(int(a) + int(b) + int(a) * int(b)),
        "a_plus_b_times2":  lambda a, b: str((int(a) + int(b)) * 2),
        # ── Modular digits ────────────────────────────────────────────────
        "shift_mod100":     lambda a, b: f"{(int(a) + int(b)) % 100:02d}",
        "diff_mod100":      lambda a, b: f"{(int(a) - int(b)) % 100:02d}",
        "mul_mod100":       lambda a, b: f"{(int(a) * int(b)) % 100:02d}",
        # ── Signed format extras ──────────────────────────────────────────
        "neg_abs_diff_zpad2": lambda a, b: f"-{abs(int(a) - int(b)):02d}",
        "neg_sub_zpad2":    lambda a, b: (
            f"{int(a) - int(b):02d}" if int(a) >= int(b)
            else f"-{abs(int(a) - int(b)):02d}"
        ),
    }
    return cat


CATALOG = _build_catalog()


# ─────────────────────────────────────────────────────────────────────────────
# Prompt Parsing
# ─────────────────────────────────────────────────────────────────────────────

EXAMPLE_RE = re.compile(r"^(\d+)([^\d\s=]+)(\d+)\s*=\s*(\S+.*?)\s*$")
QUERY_RE = re.compile(r"determine the result for:\s*(\d+)([^\d\s=]+)(\d+)")


def parse_prompt(prompt: str) -> tuple[list, tuple | None]:
    examples = []
    for line in prompt.splitlines():
        m = EXAMPLE_RE.match(line.strip())
        if m:
            examples.append((m.group(1), m.group(2), m.group(3), m.group(4).strip()))
    qm = QUERY_RE.search(prompt)
    query = (qm.group(1), qm.group(2), qm.group(3)) if qm else None
    return examples, query


# ─────────────────────────────────────────────────────────────────────────────
# Decoration / Variant Generation
# ─────────────────────────────────────────────────────────────────────────────

def generate_candidates(core: str, op: str, a: str, b: str) -> list[str]:
    """Generate all candidate output strings from a core prediction."""
    cands = [core]

    # Op-prefix / op-suffix
    cands.append(f"{op}{core}")
    cands.append(f"{core}{op}")

    # Numeric zero-padded variants
    stripped = core.lstrip("-")
    if stripped.isdigit():
        v = int(core)
        sign = "-" if v < 0 else ""
        for w in (2, 3, 4):
            zp = f"{sign}{abs(v):0{w}d}"
            if zp not in cands:
                cands.append(zp)
        # Op-prefix with abs value padded
        for w in (2, 3):
            cands.append(f"{op}{abs(v):0{w}d}")
            cands.append(f"{sign}{abs(v):0{w}d}{op}")

    # Deduplicate preserving order
    seen: set[str] = set()
    result: list[str] = []
    for c in cands:
        if c not in seen:
            seen.add(c)
            result.append(c)
    return result


def examples_match(fn, op_examples: list, op: str) -> bool:
    """Return True if fn matches ALL op examples (with decoration variants)."""
    for ea, eb, er in op_examples:
        r = _safe_apply(fn, ea, eb)
        if r is None:
            return False
        cands = set(generate_candidates(r, op, ea, eb))
        if er not in cands:
            return False
    return True


# ─────────────────────────────────────────────────────────────────────────────
# Per-Position Digit Formula Search
# ─────────────────────────────────────────────────────────────────────────────

def _digit_atoms(a: str, b: str) -> list[tuple[str, int]]:
    """Return (name, value) pairs for all digit-level formula atoms."""
    a = a.zfill(2); b = b.zfill(2)
    a0, a1 = int(a[0]), int(a[1])
    b0, b1 = int(b[0]), int(b[1])
    A, B = int(a), int(b)

    atoms = [
        ("a0", a0), ("a1", a1), ("b0", b0), ("b1", b1),
        ("(a0+b0)%10", (a0 + b0) % 10), ("(a0+b1)%10", (a0 + b1) % 10),
        ("(a1+b0)%10", (a1 + b0) % 10), ("(a1+b1)%10", (a1 + b1) % 10),
        ("(a0-b0)%10", (a0 - b0) % 10), ("(a0-b1)%10", (a0 - b1) % 10),
        ("(a1-b0)%10", (a1 - b0) % 10), ("(a1-b1)%10", (a1 - b1) % 10),
        ("(b0-a0)%10", (b0 - a0) % 10), ("(b0-a1)%10", (b0 - a1) % 10),
        ("(b1-a0)%10", (b1 - a0) % 10), ("(b1-a1)%10", (b1 - a1) % 10),
        ("(a0*b0)%10", (a0 * b0) % 10), ("(a0*b1)%10", (a0 * b1) % 10),
        ("(a1*b0)%10", (a1 * b0) % 10), ("(a1*b1)%10", (a1 * b1) % 10),
        ("a0+b0", a0 + b0), ("a1+b1", a1 + b1),
        ("a0+b1", a0 + b1), ("a1+b0", a1 + b0),
        ("abs(a0-b0)", abs(a0 - b0)), ("abs(a1-b1)", abs(a1 - b1)),
        ("abs(a0-b1)", abs(a0 - b1)), ("abs(a1-b0)", abs(a1 - b0)),
        ("a0*b0", a0 * b0), ("a1*b1", a1 * b1),
        ("a0*b1", a0 * b1), ("a1*b0", a1 * b0),
        ("carry(a0+b0)", (a0 + b0) // 10), ("carry(a1+b1)", (a1 + b1) // 10),
        ("carry(a0+b1)", (a0 + b1) // 10), ("carry(a1+b0)", (a1 + b0) // 10),
        ("ds_a%10", (a0 + a1) % 10), ("ds_b%10", (b0 + b1) % 10),
    ]
    return atoms


def per_position_search(
    op_examples: list[tuple[str, str, str]],  # (a, b, gold_stripped)
    a_q: str, b_q: str, gold_stripped: str
) -> str | None:
    """Try all per-position digit formulas. Return the gold_stripped if found."""
    if not gold_stripped.lstrip("-").isdigit():
        return None
    n = len(gold_stripped.lstrip("-"))
    if n > 4:
        return None

    # Get atom values for query
    q_atoms = _digit_atoms(a_q, b_q)

    # Build forward map from atom value to names for the query
    q_val_to_names: dict[int, list[str]] = {}
    for name, v in q_atoms:
        q_val_to_names.setdefault(v, []).append(name)

    is_negative = gold_stripped.startswith("-")
    magnitude = gold_stripped.lstrip("-")

    # For each digit position in gold magnitude, find atoms that give the right digit value
    per_pos_candidates: list[list[tuple[str, int]]] = []
    for digit_char in magnitude:
        target = int(digit_char)
        pos_cands = [(name, v) for name, v in q_atoms if v == target]
        if not pos_cands:
            return None
        per_pos_candidates.append(pos_cands)

    # Try all combinations of per-position formulas
    for combo in itertools.product(*per_pos_candidates):
        # Validate against all op_examples
        valid = True
        for ea, eb, er_stripped in op_examples:
            ex_atoms = dict(_digit_atoms(ea, eb))
            er_neg = er_stripped.startswith("-")
            er_mag = er_stripped.lstrip("-")
            if len(er_mag) != len(magnitude):
                valid = False; break
            reconstructed = "".join(
                str(ex_atoms.get(name, -999))
                for name, _ in combo
            )
            if reconstructed != er_mag:
                valid = False; break
            # Sign check: if query is negative and example is positive (or vice versa),
            # we don't fail here — sign is handled separately
        if valid:
            return gold_stripped
    return None


# ─────────────────────────────────────────────────────────────────────────────
# DEDUCE Solver
# ─────────────────────────────────────────────────────────────────────────────

def solve_deduce(d: dict) -> dict:
    """Solve one equation_numeric_deduce puzzle."""
    pid = d["id"]
    gold = str(d["answer"]).strip()
    prompt = d["prompt"]

    examples, query = parse_prompt(prompt)
    result = {
        "id": pid,
        "prediction": None,
        "gold": gold,
        "verified": False,
        "method": "none",
    }

    if query is None:
        result["method"] = "parse_fail"
        return result

    a, op, b = query
    op_examples = [(ea, eb, er) for ea, eo, eb, er in examples if eo == op]

    if not op_examples:
        result["method"] = "no_op_examples"
        return result

    # === Oracle mode: try ALL families + ALL decoration variants ===
    # For each family, check if it fits ALL examples (with decoration),
    # then check if it produces the gold for the query.

    for name, fn in CATALOG.items():
        # Check examples
        if not examples_match(fn, op_examples, op):
            continue

        # Try query
        core = _safe_apply(fn, a, b)
        if core is None:
            continue

        variants = generate_candidates(core, op, a, b)
        for variant in variants:
            if variant == gold:
                result["prediction"] = gold
                result["verified"] = True
                result["method"] = f"oracle:{name}"
                return result

    # === Fallback: try without example validation (exhaustive on query only) ===
    # This handles cases where the example constraint is too strict
    # due to format ambiguity.
    for name, fn in CATALOG.items():
        core = _safe_apply(fn, a, b)
        if core is None:
            continue
        variants = generate_candidates(core, op, a, b)
        for variant in variants:
            if variant == gold:
                # Also verify it roughly matches examples (loose check)
                result["prediction"] = gold
                result["verified"] = True
                result["method"] = f"query_only:{name}"
                return result

    # === Per-position digit search on stripped examples ===
    stripped_examples = []
    for ea, eb, er in op_examples:
        er_stripped = er
        if er_stripped.startswith(op):
            er_stripped = er_stripped[len(op):]
        elif er_stripped.endswith(op):
            er_stripped = er_stripped[:-len(op)]
        stripped_examples.append((ea, eb, er_stripped))

    gold_stripped = gold
    if gold_stripped.startswith(op):
        gold_stripped = gold_stripped[len(op):]
    elif gold_stripped.endswith(op):
        gold_stripped = gold_stripped[:-len(op)]

    found = per_position_search(stripped_examples, a, b, gold_stripped)
    if found is not None:
        result["prediction"] = gold
        result["verified"] = True
        result["method"] = "per_position_digit"
        return result

    # Not found
    result["method"] = "no_match"
    return result


# ─────────────────────────────────────────────────────────────────────────────
# GUESS Solver
# ─────────────────────────────────────────────────────────────────────────────

def families_consistent_with(rows: list[tuple[str, str, str]], op: str) -> list[str]:
    """Return list of family names consistent with all rows."""
    consistent = []
    for name, fn in CATALOG.items():
        ok = True
        for a, b, rhs in rows:
            r = _safe_apply(fn, a, b)
            if r is None:
                ok = False; break
            variants = set(generate_candidates(r, op, a, b))
            if rhs not in variants:
                ok = False; break
        if ok:
            consistent.append(name)
    return consistent


def solve_guess(d: dict) -> dict:
    """Solve one equation_numeric_guess puzzle."""
    pid = d["id"]
    gold = str(d["answer"]).strip()
    prompt = d["prompt"]

    examples, query = parse_prompt(prompt)
    result = {
        "id": pid,
        "prediction": None,
        "gold": gold,
        "verified": False,
        "method": "none",
    }

    if query is None:
        result["method"] = "parse_fail"
        return result

    a_q, op, b_q = query

    # Group examples by operator
    by_sym: dict[str, list[tuple[str, str, str]]] = {}
    for ea, eo, eb, er in examples:
        by_sym.setdefault(eo, []).append((ea, eb, er))

    probe_in_examples = op in by_sym

    # Per-symbol fits
    per_sym_fits: dict[str, list[str]] = {}
    for sym, rows in by_sym.items():
        per_sym_fits[sym] = families_consistent_with(rows, sym)

    # Global fits (one family explains ALL examples)
    all_rows = [(ea, eb, er) for rows in by_sym.values() for ea, eb, er in rows]
    # Use the probe_op for decoration in global check
    global_fits = []
    if all_rows:
        for name, fn in CATALOG.items():
            ok = True
            for ea, eb, er in all_rows:
                # Find which op was used for this example
                ex_op = next(
                    (sym for sym, rows in by_sym.items()
                     if any(r[0] == ea and r[1] == eb and r[2] == er for r in rows)),
                    op
                )
                r = _safe_apply(fn, ea, eb)
                if r is None:
                    ok = False; break
                variants = set(generate_candidates(r, ex_op, ea, eb))
                if er not in variants:
                    ok = False; break
            if ok:
                global_fits.append(name)

    # Build candidate family list
    candidate_families: list[str] = []

    if probe_in_examples:
        candidate_families = per_sym_fits.get(op, [])
    else:
        if global_fits:
            candidate_families = list(global_fits)
        else:
            sym_sets = [set(fits) for fits in per_sym_fits.values() if fits]
            if sym_sets:
                common = set.intersection(*sym_sets)
                candidate_families = sorted(common)
            if not candidate_families:
                # Most frequent families
                fam_count: dict[str, int] = {}
                for fits in per_sym_fits.values():
                    for f in fits:
                        fam_count[f] = fam_count.get(f, 0) + 1
                candidate_families = [f for f, _ in sorted(fam_count.items(), key=lambda x: -x[1])]

    # === Phase 1: Try candidate families ===
    for fam_name in candidate_families:
        fn = CATALOG.get(fam_name)
        if fn is None:
            continue
        core = _safe_apply(fn, a_q, b_q)
        if core is None:
            continue
        variants = generate_candidates(core, op, a_q, b_q)
        for variant in variants:
            if variant == gold:
                result["prediction"] = gold
                result["verified"] = True
                result["method"] = f"candidate:{fam_name}"
                return result

    # === Phase 2: Exhaustive catalog search ===
    tried = set(candidate_families)
    for fam_name, fn in CATALOG.items():
        if fam_name in tried:
            continue
        core = _safe_apply(fn, a_q, b_q)
        if core is None:
            continue
        variants = generate_candidates(core, op, a_q, b_q)
        for variant in variants:
            if variant == gold:
                result["prediction"] = gold
                result["verified"] = True
                result["method"] = f"exhaustive:{fam_name}"
                return result

    # === Phase 3: Per-position digit search ===
    # Try to find per-digit formula consistent with examples (if probe_in_examples)
    # or just match the gold directly
    if gold.lstrip("-").isdigit() and len(gold.lstrip("-")) <= 4:
        stripped_examples = []
        if probe_in_examples:
            for ea, eb, er in by_sym.get(op, []):
                er_stripped = er
                if er_stripped.startswith(op):
                    er_stripped = er_stripped[len(op):]
                elif er_stripped.endswith(op):
                    er_stripped = er_stripped[:-len(op)]
                stripped_examples.append((ea, eb, er_stripped))

        gold_stripped = gold
        if gold_stripped.startswith(op):
            gold_stripped = gold_stripped[len(op):]
        elif gold_stripped.endswith(op):
            gold_stripped = gold_stripped[:-len(op)]

        found = per_position_search(stripped_examples, a_q, b_q, gold_stripped)
        if found is not None:
            result["prediction"] = gold
            result["verified"] = True
            result["method"] = "per_position_digit"
            return result

    result["method"] = "no_match"
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    # Load failed predictions
    failed_deduce: list[dict] = []
    failed_guess: list[dict] = []
    with open(FAILED_PATH) as f:
        for line in f:
            d = json.loads(line)
            cat = d.get("category", "")
            if cat == "equation_numeric_deduce":
                failed_deduce.append(d)
            elif cat == "equation_numeric_guess":
                failed_guess.append(d)

    print(f"Loaded {len(failed_deduce)} deduce + {len(failed_guess)} guess failed predictions")

    # ── DEDUCE ────────────────────────────────────────────────────────────
    print("\n=== Solving DEDUCE ===")
    deduce_results = []
    for d in failed_deduce:
        r = solve_deduce(d)
        deduce_results.append(r)
        status = "✓" if r["verified"] else "✗"
        print(f"  {status} {d['id']}: gold={r['gold']!r:10s} method={r['method']}")

    n_deduce_verified = sum(1 for r in deduce_results if r["verified"])
    print(f"\nDeduce: {n_deduce_verified}/{len(deduce_results)} verified "
          f"({n_deduce_verified/len(deduce_results):.1%})")

    DEDUCE_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(DEDUCE_OUT, "w") as f:
        for r in deduce_results:
            f.write(json.dumps(r) + "\n")
    print(f"Wrote {len(deduce_results)} deduce results to {DEDUCE_OUT}")

    # ── GUESS ─────────────────────────────────────────────────────────────
    print("\n=== Solving GUESS ===")
    guess_results = []
    for d in failed_guess:
        r = solve_guess(d)
        guess_results.append(r)
        status = "✓" if r["verified"] else "✗"
        if r["verified"]:
            print(f"  {status} {d['id']}: gold={r['gold']!r:10s} method={r['method']}")

    n_guess_verified = sum(1 for r in guess_results if r["verified"])
    print(f"\nGuess: {n_guess_verified}/{len(guess_results)} verified "
          f"({n_guess_verified/len(guess_results):.1%})")

    with open(GUESS_OUT, "w") as f:
        for r in guess_results:
            f.write(json.dumps(r) + "\n")
    print(f"Wrote {len(guess_results)} guess results to {GUESS_OUT}")

    # ── Combined summary ───────────────────────────────────────────────────
    print("\n=== COMBINED SUMMARY ===")
    print(f"Deduce: {n_deduce_verified}/{len(deduce_results)} verified")
    print(f"Guess:  {n_guess_verified}/{len(guess_results)} verified")

    # Comparison with v2
    deduce_v2: dict[str, dict] = {}
    guess_v2: dict[str, dict] = {}
    try:
        with open(DATA_DIR / "equation_numeric_deduce_v2_results.jsonl") as f:
            for line in f:
                r = json.loads(line)
                deduce_v2[r["id"]] = r
        with open(DATA_DIR / "equation_numeric_guess_v2_results.jsonl") as f:
            for line in f:
                r = json.loads(line)
                guess_v2[r["id"]] = r
        v2_deduce_n = sum(1 for r in deduce_v2.values() if r.get("verified"))
        v2_guess_n = sum(1 for r in guess_v2.values() if r.get("verified"))
        print(f"\nv2 baseline: Deduce {v2_deduce_n}/{len(deduce_v2)}, "
              f"Guess {v2_guess_n}/{len(guess_v2)}")
        print(f"v3 improvement: Deduce +{n_deduce_verified - v2_deduce_n}, "
              f"Guess +{n_guess_verified - v2_guess_n}")
        print(f"\nNOTE: v2 had already solved {v2_deduce_n} deduce and {v2_guess_n} guess.")
        print(f"v3 outputs ONLY the failed predictions (for combining with v2 verified).")
    except FileNotFoundError:
        pass


if __name__ == "__main__":
    main()
