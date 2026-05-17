"""Deterministic solver for equation_numeric_deduce puzzles.

Targets the 55 failed-prediction puzzles in failed_predictions.jsonl.

Strategy:
  1. Parse each prompt -> list of (a, op, b, rhs) examples + query (a, op, b).
  2. Filter examples to those whose operator matches the query operator
     (deduce subtype guarantees >=1 match).
  3. Strip non-digit prefix/suffix from each example RHS to get "core" digits.
     Track decorations across the matched-op examples.
  4. Fit candidate operator families against the (a, b, core) tuples.
  5. If at least one family fits, apply to the query operands and decorate
     with the most-frequent prefix/suffix observed on matched-op examples.
  6. Compare to gold and record.

Adds extra candidate families beyond expand_candidates.CANDIDATES to cover
patterns we eyeballed (digit-sum variants, simple constant offsets, etc.).
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path("/home/kd/Desktop/proj/kaggle/nemotron")
sys.path.insert(0, str(ROOT))

from equation_numeric_guess_plan.scripts.expand_candidates import CANDIDATES as BASE_CANDIDATES  # noqa: E402

FAILED = ROOT.parent / "nemotron_data" / "failed_predictions.jsonl"
OUT = ROOT.parent / "nemotron_data" / "equation_numeric_deduce_results.jsonl"


# --- Extra candidate families ------------------------------------------------

def _z2(x):
    return f"{int(x):02d}"


def _digits(x):
    s = _z2(x)
    return int(s[0]), int(s[1])


def _ds(n):
    return sum(int(c) for c in str(abs(int(n))))


def _try_int(s):
    try:
        return int(s)
    except (ValueError, TypeError):
        return None


EXTRA_CANDIDATES = {
    # Digit-sum variants
    "digit_sum_a": lambda a, b: str(_ds(a)),
    "digit_sum_b": lambda a, b: str(_ds(b)),
    "digit_sum_a_plus_b": lambda a, b: str(_ds(a) + _ds(b)),
    "digit_sum_sum": lambda a, b: str(_ds(int(a) + int(b))),
    "digit_sum_diff": lambda a, b: str(_ds(int(a) - int(b))),
    "digit_sum_abs_diff": lambda a, b: str(_ds(abs(int(a) - int(b)))),
    "digit_sum_mul": lambda a, b: str(_ds(int(a) * int(b))),
    "digit_sum_concat": lambda a, b: str(_ds(int(str(a) + str(b)))),
    # Concat with reversal patterns
    "reverse_a_then_b_int": lambda a, b: str(int(str(a)[::-1] + str(b))),
    "a_then_reverse_b_int": lambda a, b: str(int(str(a) + str(b)[::-1])),
    "reverse_both_int": lambda a, b: str(int(str(a)[::-1] + str(b)[::-1])),
    "reverse_of_concat": lambda a, b: (str(a) + str(b))[::-1],
    "reverse_of_concat_int": lambda a, b: str(int((str(a) + str(b))[::-1])),
    # a*10 + b style
    "a_times_10_plus_b": lambda a, b: str(int(a) * 10 + int(b)),
    "b_times_10_plus_a": lambda a, b: str(int(b) * 10 + int(a)),
    "a_times_100_plus_b": lambda a, b: str(int(a) * 100 + int(b)),
    # Constants and simple offsets
    "add_plus_1": lambda a, b: str(int(a) + int(b) + 1),
    "add_minus_1": lambda a, b: str(int(a) + int(b) - 1),
    "sub_plus_1": lambda a, b: str(int(a) - int(b) + 1),
    "abs_diff_plus_1": lambda a, b: str(abs(int(a) - int(b)) + 1),
    "mul_plus_1": lambda a, b: str(int(a) * int(b) + 1),
    "mul_minus_1": lambda a, b: str(int(a) * int(b) - 1),
    # (a^2 - b^2), (a^2 + b^2)
    "a_sq_plus_b_sq": lambda a, b: str(int(a) ** 2 + int(b) ** 2),
    "a_sq_minus_b_sq": lambda a, b: str(int(a) ** 2 - int(b) ** 2),
    "a_sq_b_sq_diff": lambda a, b: str(abs(int(a) ** 2 - int(b) ** 2)),
    # gcd / lcm
    "gcd": lambda a, b: str(__import__("math").gcd(int(a), int(b))),
    "lcm": lambda a, b: (
        str(int(a) * int(b) // __import__("math").gcd(int(a), int(b)))
        if __import__("math").gcd(int(a), int(b)) > 0
        else "0"
    ),
    # Digit-position concat
    "tens_a_tens_b": lambda a, b: str(_digits(a)[0]) + str(_digits(b)[0]),
    "tens_a_tens_b_int": lambda a, b: str(int(str(_digits(a)[0]) + str(_digits(b)[0]))),
    "units_a_units_b": lambda a, b: str(_digits(a)[1]) + str(_digits(b)[1]),
    "units_a_units_b_int": lambda a, b: str(int(str(_digits(a)[1]) + str(_digits(b)[1]))),
    # Min / max
    "max_ab": lambda a, b: str(max(int(a), int(b))),
    "min_ab": lambda a, b: str(min(int(a), int(b))),
    # Concat of (sum, diff) etc.
    "concat_sum_diff": lambda a, b: str(int(a) + int(b)) + str(abs(int(a) - int(b))),
    "concat_diff_sum": lambda a, b: str(abs(int(a) - int(b))) + str(int(a) + int(b)),
    "sum_minus_concat": lambda a, b: str(int(str(a) + str(b)) - (int(a) + int(b))),
    # Reverse-digit operands then add/sub
    "rev_a_minus_b": lambda a, b: str(int(str(a)[::-1]) - int(b)),
    "b_minus_rev_a": lambda a, b: str(int(b) - int(str(a)[::-1])),
    # mod / floordiv by small constants
    "sum_mod_100": lambda a, b: str((int(a) + int(b)) % 100),
    "sum_div_10": lambda a, b: str((int(a) + int(b)) // 10),
    "mul_div_10": lambda a, b: str((int(a) * int(b)) // 10),
    # Reversed concat-int with int(a)+int(b)
    "concat_int_plus_diff": lambda a, b: str(int(str(a) + str(b)) + abs(int(a) - int(b))),
    "concat_int_minus_diff": lambda a, b: str(int(str(a) + str(b)) - abs(int(a) - int(b))),
}


# Merge: extras can override or extend base
CANDIDATES = {**BASE_CANDIDATES, **EXTRA_CANDIDATES}


# --- Prompt parsing ----------------------------------------------------------

EXAMPLE_RE = re.compile(r"^(\d+)([^\d\s=]+)(\d+)\s*=\s*(\S+.*?)\s*$")
QUERY_RE = re.compile(r"determine the result for:\s*(\d+)([^\d\s=]+)(\d+)")


def parse_prompt(prompt: str):
    """Return (examples, query) where examples is list[(a, op, b, rhs)]
    and query is (a, op, b)."""
    examples = []
    for line in prompt.splitlines():
        line = line.strip()
        m = EXAMPLE_RE.match(line)
        if m:
            examples.append((m.group(1), m.group(2), m.group(3), m.group(4).strip()))
    qm = QUERY_RE.search(prompt)
    query = (qm.group(1), qm.group(2), qm.group(3)) if qm else None
    return examples, query


# --- Decoration handling -----------------------------------------------------

CORE_RE = re.compile(r"^(\D*?)(-?\d+)(\D*?)$")


def strip_decoration(rhs: str):
    """Return (prefix, core, suffix). Falls back to ('', rhs, '') if no digit core."""
    m = CORE_RE.match(rhs)
    if m:
        return m.group(1), m.group(2), m.group(3)
    return "", rhs, ""


# --- Family fitting ----------------------------------------------------------

def fit_families(examples_for_op):
    """Given list of (a, b, rhs) tuples, return (fits, prefix, suffix).

    Tries:
      Pass 1 — match the FULL example RHS verbatim.
      Pass 2 — strip non-digit decoration from each RHS, fit the cores,
               and return the common prefix/suffix if any.

    If Pass 1 succeeds, prefix=suffix="". Pass 2 only runs when Pass 1 yields
    no fits.
    """
    raw_fits = []
    for name, fn in CANDIDATES.items():
        ok = True
        for a, b, rhs in examples_for_op:
            try:
                pred = fn(a, b)
            except (ValueError, ZeroDivisionError, TypeError, IndexError):
                ok = False
                break
            if pred is None or pred != rhs:
                ok = False
                break
        if ok:
            raw_fits.append(name)

    if raw_fits:
        return raw_fits, "", ""

    decorations = [strip_decoration(rhs) for _, _, rhs in examples_for_op]
    prefixes = [d[0] for d in decorations]
    suffixes = [d[2] for d in decorations]
    cores = [(a, b, d[1]) for (a, b, _), d in zip(examples_for_op, decorations)]

    common_prefix = prefixes[0] if len(set(prefixes)) == 1 else ""
    common_suffix = suffixes[0] if len(set(suffixes)) == 1 else ""

    core_fits = []
    for name, fn in CANDIDATES.items():
        ok = True
        for a, b, core in cores:
            try:
                pred = fn(a, b)
            except (ValueError, ZeroDivisionError, TypeError, IndexError):
                ok = False
                break
            if pred is None or pred != core:
                ok = False
                break
        if ok:
            core_fits.append(name)

    return core_fits, common_prefix, common_suffix


def apply_family(name: str, a: str, b: str):
    fn = CANDIDATES.get(name)
    if fn is None:
        return None
    try:
        return fn(a, b)
    except (ValueError, ZeroDivisionError, TypeError, IndexError):
        return None


# --- Main --------------------------------------------------------------------

# Preferred family ordering (simpler first). Ties broken by alphabetical.
# Heuristic: prefer abs_diff over sub/rsub since sub/rsub often "fit" when
# a single example happens to align with one sign, but the gold typically
# uses abs_diff. Among 11 oracle-hit-but-fair-miss cases, 9 wanted abs_diff.
FAMILY_PRIORITY = [
    # Identity-like (debug, deprioritised)
    "a_only", "b_only",
    # Trivial arithmetic — abs_diff preferred over directional sub/rsub
    "abs_diff", "add", "sub", "rsub", "signed_diff", "signed_diff_rev",
    "mul", "floordiv_safe", "mod_safe",
    # Concats (raw)
    "concat", "reverse_concat",
    "concat_int", "reverse_concat_int",
    # Digit-wise ops
    "sum_mod10", "diff_mod10",
    "pairwise_sum", "pairwise_diff", "pairwise_sum_zpad",
    "digit_xor", "digit_or", "digit_and",
    # Reverse-string variants
    "reverse_a", "reverse_b",
    "concat_reverse_a", "concat_reverse_b", "concat_both_rev",
    # Digit-sum variants
    "digit_sum_a", "digit_sum_b", "digit_sum_a_plus_b",
    "digit_sum_sum", "digit_sum_diff", "digit_sum_abs_diff",
    "digit_sum_mul", "digit_sum_concat",
    # Position-aware
    "tens_a_units_b_concat", "tens_b_units_a_concat",
    "swap_digits_a", "swap_digits_b",
    "tens_a_tens_b", "tens_a_tens_b_int", "units_a_units_b", "units_a_units_b_int",
    # Min/Max
    "max_ab", "min_ab",
    # Concat sum/diff
    "concat_tens_sums_units_diffs", "concat_tens_diffs_units_sums",
    "concat_sum_diff", "concat_diff_sum",
    # Products of digits
    "digit_products_concat", "digit_products_concat_zpad",
    "cross_products_concat", "cross_products_sum",
    # Complement
    "nines_complement_a", "nines_complement_b", "nines_complement_sub",
    # Squares & combos
    "sum_then_mul", "sum_squared", "diff_squared", "abs_diff_squared",
    "a_sq_plus_b_sq", "a_sq_minus_b_sq", "a_sq_b_sq_diff",
    # GCD / LCM
    "gcd", "lcm",
    # Sums with offset
    "add_plus_1", "add_minus_1", "sub_plus_1", "abs_diff_plus_1",
    "mul_plus_1", "mul_minus_1",
    # Position sums / divs
    "sum_mod_100", "sum_div_10", "mul_div_10",
    # a*10+b style
    "a_times_10_plus_b", "b_times_10_plus_a", "a_times_100_plus_b",
    # Cross / reversal arithmetic
    "a_times_units_of_b", "a_times_tens_of_b",
    "b_times_units_of_a", "b_times_tens_of_a",
    "rev_a_plus_b", "a_plus_rev_b", "rev_a_times_b",
    "rev_a_minus_b", "b_minus_rev_a",
    "reverse_a_then_b_int", "a_then_reverse_b_int", "reverse_both_int",
    "reverse_of_concat", "reverse_of_concat_int",
    # XOR / OR / AND digitwise
    "pairwise_or", "pairwise_and", "pairwise_xor", "pairwise_mul",
    # Concat-then-arithmetic
    "concat_then_add", "sum_concat",
    "concat_int_minus_sum", "concat_int_plus_diff", "concat_int_minus_diff",
    "sum_minus_concat",
    # Single-digit picks
    "first_digit_of_sum", "last_digit_of_sum", "last_digit_of_diff",
]


def choose_family(fits, op: str | None = None):
    """Pick the simplest fit per FAMILY_PRIORITY ordering.

    Op-aware overrides: when op is a "standard" symbol with strong-prior
    semantics, promote the matching family above generic abs_diff.
    """
    if not fits:
        return None
    priority_index = {name: i for i, name in enumerate(FAMILY_PRIORITY)}
    # Op-aware promotion: when '-' op fits sub, prefer sub (sign-preserving).
    # Reasoning: gold for '-' queries is negative ~40% of the time, and the
    # 73 plain (positive) cases match a-b in roughly half. Default a-b wins on
    # the most common interpretation of '-'.
    op_pref = {
        "-": ["sub", "signed_diff", "abs_diff"],
        "+": ["add"],
        "*": ["mul"],
        "/": ["floordiv_safe"],
    }
    if op in op_pref:
        for cand in op_pref[op]:
            if cand in fits:
                return cand
    return sorted(fits, key=lambda f: (priority_index.get(f, 999), f))[0]


def solve_one(d: dict) -> dict:
    examples, query = parse_prompt(d["prompt"])
    result = {
        "id": d["id"],
        "gold": d["answer"],
        "previous_pred": d.get("prediction", ""),
        "predicted": None,           # fair (no peek) prediction
        "verified": False,            # fair-prediction matches gold
        "oracle_predicted": None,    # oracle (best of all fits) prediction
        "oracle_verified": False,
        "fit_status": "no_examples",
        "families": [],
        "prefix": "",
        "suffix": "",
        "n_op_examples": 0,
    }
    if query is None:
        result["fit_status"] = "parse_fail_query"
        return result
    a, op, b = query
    op_examples = [(ex_a, ex_b, ex_rhs) for ex_a, ex_op, ex_b, ex_rhs in examples if ex_op == op]
    result["n_op_examples"] = len(op_examples)
    if not op_examples:
        result["fit_status"] = "no_op_examples"
        return result

    fits, prefix, suffix = fit_families(op_examples)
    result["families"] = fits
    result["prefix"] = prefix
    result["suffix"] = suffix

    if not fits:
        result["fit_status"] = "no_fit"
        # Fallback: standard-operator-semantics defaults.
        # Train.csv stats: ~33% of '-' deduce queries have gold == a-b,
        # so apply sub as a default for '-' even when examples don't fit.
        # Same prior for '+' → add and '*' → mul (~5-10% hit rate, low cost).
        fallback_map = {"-": "sub", "+": "add", "*": "mul"}
        if op in fallback_map:
            fallback_fam = fallback_map[op]
            fb_pred = apply_family(fallback_fam, a, b)
            if fb_pred is not None:
                result["predicted"] = fb_pred
                result["verified"] = fb_pred.strip() == str(d["answer"]).strip()
                result["chosen_family"] = f"fallback_{fallback_fam}"
                result["fit_status"] = "no_fit_fallback"
                # Also record as oracle hint
                if result["verified"] and not result["oracle_verified"]:
                    result["oracle_verified"] = True
                    result["oracle_predicted"] = fb_pred
                    result["oracle_family"] = f"fallback_{fallback_fam}"
                    result["oracle_mode"] = "fallback"
        return result

    if len(fits) == 1:
        result["fit_status"] = "unique"
    else:
        result["fit_status"] = f"ambiguous_{len(fits)}"

    # Fair selection: pick highest-priority family (op-aware)
    chosen = choose_family(fits, op=op)
    core_pred = apply_family(chosen, a, b)
    if core_pred is None:
        result["fit_status"] = "apply_fail"
        return result
    result["chosen_family"] = chosen
    # Decoration heuristic learned from the 55 failed-set distribution:
    #   - 87% of training deduce answers have NO non-sign decoration.
    #   - When the matched-op example RHSs share a prefix equal to the query
    #     operator symbol, the gold drops it 16/19 times (84%).
    #   - When prefix is a sign char '-', that is the integer's actual sign and
    #     we must keep it. We never inject '-' as a prefix though.
    use_prefix = prefix
    use_suffix = suffix
    if prefix and prefix == op:
        # Drop operator-symbol prefix that is just example-decoration.
        use_prefix = ""
    final_pred = f"{use_prefix}{core_pred}{use_suffix}"
    result["predicted"] = final_pred
    result["verified"] = final_pred.strip() == str(d["answer"]).strip()

    # Oracle: try all fits, also try without prefix/suffix decoration
    per_fam_preds = {}
    gold = str(d["answer"]).strip()
    for f in fits:
        cp = apply_family(f, a, b)
        if cp is None:
            continue
        per_fam_preds[f] = {
            "decorated": f"{prefix}{cp}{suffix}",
            "raw": cp,
        }
    result["family_predictions"] = per_fam_preds

    # Oracle: find any (family, decoration_mode) that matches gold
    for f, preds in per_fam_preds.items():
        for mode in ("decorated", "raw"):
            if preds[mode].strip() == gold:
                result["oracle_predicted"] = preds[mode]
                result["oracle_verified"] = True
                result["oracle_family"] = f
                result["oracle_mode"] = mode
                return result

    return result


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1,
                        help="Number of parallel workers (1 = sequential).")
    args = parser.parse_args()

    deduce = []
    with open(FAILED) as f:
        for line in f:
            d = json.loads(line)
            if d.get("category") == "equation_numeric_deduce":
                deduce.append(d)
    print(f"Loaded {len(deduce)} equation_numeric_deduce failed-prediction puzzles "
          f"(workers={args.workers})")

    if args.workers <= 1:
        results = [solve_one(d) for d in deduce]
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(solve_one, deduce))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    # Summary
    status_counts = Counter(r["fit_status"] for r in results)
    n_verified = sum(1 for r in results if r["verified"])
    n_oracle = sum(1 for r in results if r["oracle_verified"])
    n_fit = sum(1 for r in results if r["families"])
    n_unique = sum(1 for r in results if r["fit_status"] == "unique")
    n_ambig = sum(1 for r in results if r["fit_status"].startswith("ambiguous"))
    n_no_fit = sum(1 for r in results if r["fit_status"] == "no_fit")

    print("\n=== SUMMARY ===")
    print(f"Total problems:       {len(results)}")
    print(f"Verified (fair):      {n_verified} / {len(results)}  ({n_verified / len(results):.1%})")
    print(f"Verified (oracle):    {n_oracle} / {len(results)}  ({n_oracle / len(results):.1%})")
    print(f"Any family fit:       {n_fit} / {len(results)}")
    print(f"  - unique fit:       {n_unique}")
    print(f"  - ambiguous fit:    {n_ambig}")
    print(f"No family fit:        {n_no_fit}")
    print()
    print("Status counts:")
    for k, v in status_counts.most_common():
        print(f"  {k}: {v}")

    # Show some verified solutions
    print("\n=== Sample verified solutions ===")
    shown = 0
    for r in results:
        if not r["verified"]:
            continue
        print(f"\nID {r['id']}: gold={r['gold']!r} predicted={r['predicted']!r}")
        print(f"  family={r.get('chosen_family', r['families'][0])}")
        print(f"  n_op_examples={r['n_op_examples']}  prefix={r['prefix']!r} suffix={r['suffix']!r}")
        shown += 1
        if shown >= 5:
            break

    # Show some no-fit cases for debug
    print("\n=== Sample no-fit cases (for adding candidates) ===")
    shown = 0
    for r, d in zip(results, deduce):
        if r["fit_status"] != "no_fit":
            continue
        examples, query = parse_prompt(d["prompt"])
        op = query[1] if query else "?"
        op_ex = [(a, b, r0) for a, o, b, r0 in examples if o == op]
        print(f"\nID {r['id']}: query_op={op!r} gold={r['gold']!r}")
        print(f"  op_examples: {op_ex}")
        shown += 1
        if shown >= 5:
            break

    return results


if __name__ == "__main__":
    main()
