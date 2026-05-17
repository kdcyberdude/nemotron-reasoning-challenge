"""Run the eqnum solver on 114 failed-prediction equation_numeric_guess problems.

Strategy:
1. Parse prompt -> examples, probe.
2. Per operator-symbol fit a candidate family (from expanded catalog).
3. If probe operator was seen in examples (deduce) -> use its fitted family.
4. Else (guess subtype) -> find a single family consistent with ALL examples
   across symbols (puzzle uses one rule, symbols are decoration). Falls back
   to majority/single per-symbol family when that fails.
5. Try predicting the probe with the fitted family; also try variants:
   - operator-symbol prefix when result is negative (signed_diff rendering)
   - operator-symbol prefix when result has only 1 digit and gold typically has prefix
6. Verify against gold; record outcomes.

Run with 46 workers; budget ~30 minutes total.
"""
from __future__ import annotations

import json
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from equation_numeric_guess_plan.eqnum.classify import parse_prompt  # noqa: E402
from equation_numeric_guess_plan.eqnum.verifier import is_correct  # noqa: E402
from equation_numeric_guess_plan.scripts.expand_candidates import CANDIDATES  # noqa: E402


FAILED_PATH = Path("/home/kd/Desktop/proj/kaggle/nemotron_data/failed_predictions.jsonl")
OUT_PATH = Path("/home/kd/Desktop/proj/kaggle/nemotron_data/equation_numeric_guess_results.jsonl")


# ---------------------------------------------------------------------------
# Extra candidate families — beyond the expanded catalog. These cover more
# real-world patterns observed in the failed predictions.
# ---------------------------------------------------------------------------
def _z2(x):
    return f"{int(x):02d}"


def _str(x):
    return str(x)


EXTRA_FAMILIES: dict[str, Callable] = {
    # Zero-padded variants of arithmetic
    "add_zpad":          lambda a, b: f"{int(a) + int(b):02d}",
    "add_zpad3":         lambda a, b: f"{int(a) + int(b):03d}",
    "sub_zpad":          lambda a, b: f"{int(a) - int(b):02d}" if int(a) >= int(b) else f"{int(a) - int(b)}",
    "mul_zpad4":         lambda a, b: f"{int(a) * int(b):04d}",
    "mul_zpad3":         lambda a, b: f"{int(a) * int(b):03d}",
    "concat_int_b_a":    lambda a, b: _str(int(str(b) + str(a))),
    # Reverse-of-result variants
    "rev_str_sum":       lambda a, b: _str(int(a) + int(b))[::-1],
    "rev_str_mul":       lambda a, b: _str(int(a) * int(b))[::-1],
    "rev_str_abs_diff":  lambda a, b: _str(abs(int(a) - int(b)))[::-1],
    "rev_str_concat":    lambda a, b: (_str(a) + _str(b))[::-1],
    "rev_str_concat_int": lambda a, b: _str(int(str(a) + str(b)))[::-1],
    # Sum then reverse keeping leading-zero context
    "sum_revz2":         lambda a, b: f"{int(a) + int(b):03d}"[::-1].lstrip("0") or "0",
    # Cross digit ops
    "cross_sum":         lambda a, b: _str(int(_z2(a)[0]) * int(_z2(b)[1]) + int(_z2(a)[1]) * int(_z2(b)[0])),
    "cross_mul_concat":  lambda a, b: f"{int(_z2(a)[0]) * int(_z2(b)[1])}{int(_z2(a)[1]) * int(_z2(b)[0])}",
    "tens_a_plus_units_b": lambda a, b: _str(int(_z2(a)[0]) + int(_z2(b)[1])),
    "tens_a_times_units_b": lambda a, b: _str(int(_z2(a)[0]) * int(_z2(b)[1])),
    "units_a_times_tens_b": lambda a, b: _str(int(_z2(a)[1]) * int(_z2(b)[0])),
    # Triangle / Polynomial
    "a_plus_b_plus_ab":  lambda a, b: _str(int(a) + int(b) + int(a) * int(b)),
    "a_minus_b_plus_ab": lambda a, b: _str(int(a) - int(b) + int(a) * int(b)),
    "a_plus_b_times_two": lambda a, b: _str((int(a) + int(b)) * 2),
    "a_plus_b_times_three": lambda a, b: _str((int(a) + int(b)) * 3),
    # Digit-wise multiplication (no carry)
    "digitwise_mul_concat": lambda a, b: "".join(_str(int(da) * int(db)) for da, db in zip(_z2(a), _z2(b))),
    "digitwise_sum_zpad":   lambda a, b: "".join(f"{int(da) + int(db):02d}" for da, db in zip(_z2(a), _z2(b))),
    # ASCII / cipher-like (digit shifts)
    "shift_a_by_b":      lambda a, b: f"{(int(a) + int(b)) % 100:02d}",
    "shift_b_by_a":      lambda a, b: f"{(int(b) + int(a)) % 100:02d}",
    # Concat-and-reduce
    "concat_then_mul10": lambda a, b: _str(int(str(a) + str(b)) * 10),
    "concat_div10":      lambda a, b: _str(int(str(a) + str(b)) // 10),
    # Pairwise reverse concat
    "pairwise_rev_sum_zpad": lambda a, b: "".join(f"{int(da) + int(db):02d}" for da, db in zip(_z2(b), _z2(a))),

    # Sub keeping leading zeros (raw arithmetic but rendered with leading zeros)
    "abs_diff_zpad":     lambda a, b: f"{abs(int(a) - int(b)):02d}",
    "abs_diff_zpad3":    lambda a, b: f"{abs(int(a) - int(b)):03d}",

    # Concat-of-arithmetic
    "concat_a_sum":      lambda a, b: f"{a}{int(a) + int(b)}",
    "concat_sum_a":      lambda a, b: f"{int(a) + int(b)}{a}",
    "concat_b_sum":      lambda a, b: f"{b}{int(a) + int(b)}",
    "concat_sum_b":      lambda a, b: f"{int(a) + int(b)}{b}",
    "concat_diff_sum":   lambda a, b: f"{abs(int(a) - int(b))}{int(a) + int(b)}",
    "concat_sum_diff":   lambda a, b: f"{int(a) + int(b)}{abs(int(a) - int(b))}",
    "concat_sum_mul":    lambda a, b: f"{int(a) + int(b)}{int(a) * int(b)}",
    "concat_mul_sum":    lambda a, b: f"{int(a) * int(b)}{int(a) + int(b)}",
    "concat_a_mul":      lambda a, b: f"{a}{int(a) * int(b)}",
    "concat_mul_a":      lambda a, b: f"{int(a) * int(b)}{a}",
    "concat_b_mul":      lambda a, b: f"{b}{int(a) * int(b)}",
    "concat_mul_b":      lambda a, b: f"{int(a) * int(b)}{b}",

    # Sum + concat-of-operands
    "sum_concat_int":    lambda a, b: _str(int(a) + int(b) + int(str(a) + str(b))),

    # Squared / cubed
    "sum_squared":       lambda a, b: _str((int(a) + int(b)) ** 2),
    "diff_squared":      lambda a, b: _str((int(a) - int(b)) ** 2),
    "absdiff_squared":   lambda a, b: _str(abs(int(a) - int(b)) ** 2),
    "a_squared_plus_b":  lambda a, b: _str(int(a) ** 2 + int(b)),
    "a_plus_b_squared":  lambda a, b: _str(int(a) + int(b) ** 2),
    "a_squared":         lambda a, b: _str(int(a) ** 2),
    "b_squared":         lambda a, b: _str(int(b) ** 2),
    "ab_squared_diff":   lambda a, b: _str(int(a) ** 2 - int(b) ** 2),
    "ab_squared_sum":    lambda a, b: _str(int(a) ** 2 + int(b) ** 2),

    # Digit sums / digit ops
    "digit_sum_a":       lambda a, b: _str(sum(int(c) for c in str(a))),
    "digit_sum_b":       lambda a, b: _str(sum(int(c) for c in str(b))),
    "digit_sum_concat":  lambda a, b: _str(sum(int(c) for c in str(a) + str(b))),
    "digit_sum_a_concat_b": lambda a, b: f"{sum(int(c) for c in str(a))}{b}",
    "digit_sum_b_concat_a": lambda a, b: f"{sum(int(c) for c in str(b))}{a}",

    # Reverse operations
    "rev_a_only":        lambda a, b: _z2(a)[::-1],
    "rev_b_only":        lambda a, b: _z2(b)[::-1],
    "rev_a_sub_b":       lambda a, b: _str(int(_z2(a)[::-1]) - int(b)),
    "rev_b_sub_a":       lambda a, b: _str(int(_z2(b)[::-1]) - int(a)),
    "rev_a_plus_rev_b":  lambda a, b: _str(int(_z2(a)[::-1]) + int(_z2(b)[::-1])),
    "rev_a_mul_rev_b":   lambda a, b: _str(int(_z2(a)[::-1]) * int(_z2(b)[::-1])),
    "concat_rev_a_rev_b": lambda a, b: _z2(a)[::-1] + _z2(b)[::-1],
    "concat_rev_b_rev_a": lambda a, b: _z2(b)[::-1] + _z2(a)[::-1],

    # Bitwise on full ints
    "xor_full":          lambda a, b: _str(int(a) ^ int(b)),
    "or_full":           lambda a, b: _str(int(a) | int(b)),
    "and_full":          lambda a, b: _str(int(a) & int(b)),

    # Modular and combos
    "sum_mod100":        lambda a, b: f"{(int(a) + int(b)) % 100:02d}",
    "diff_mod100":       lambda a, b: f"{(int(a) - int(b)) % 100:02d}",
    "mul_mod100":        lambda a, b: f"{(int(a) * int(b)) % 100:02d}",

    # Concat of two arithmetics
    "concat_amul_b_plus_a":  lambda a, b: f"{int(a) * int(b)}{int(a) + int(b)}",  # dup of mul_sum
    "concat_diff_mul":   lambda a, b: f"{abs(int(a) - int(b))}{int(a) * int(b)}",
    "concat_mul_diff":   lambda a, b: f"{int(a) * int(b)}{abs(int(a) - int(b))}",

    # Truncated mul
    "mul_drop_lead_zero": lambda a, b: _str(int(a) * int(b)),  # same as mul, but explicit
    "mul_first_digit":   lambda a, b: _str(int(a) * int(b))[:1],
    "mul_last_digit":    lambda a, b: _str(int(a) * int(b))[-1:],

    # Reverse digit of result
    "rev_sum":           lambda a, b: _str(int(a) + int(b))[::-1].lstrip("0") or "0",
    "rev_mul":           lambda a, b: _str(int(a) * int(b))[::-1].lstrip("0") or "0",

    # Signed diff, displayed with op-symbol prefix when negative — handled via post-processing
}


def build_catalog() -> dict[str, Callable]:
    cat: dict[str, Callable] = {}
    for name, fn in CANDIDATES.items():
        cat[name] = fn
    for name, fn in EXTRA_FAMILIES.items():
        if name not in cat:
            cat[name] = fn
    return cat


CATALOG = build_catalog()


def safe_apply(fn: Callable, a: str, b: str) -> str | None:
    try:
        out = fn(a, b)
    except (ValueError, ZeroDivisionError, TypeError, IndexError):
        return None
    if out is None:
        return None
    return str(out)


def families_consistent_with(rows: list[tuple[str, str, str]],
                              catalog: dict[str, Callable] | None = None) -> list[str]:
    catalog = catalog or CATALOG
    consistent: list[str] = []
    for name, fn in catalog.items():
        ok = True
        for a, b, rhs in rows:
            pred = safe_apply(fn, a, b)
            if pred is None or not is_correct(pred, rhs):
                ok = False
                break
        if ok:
            consistent.append(name)
    return consistent


def strip_symbol_prefix(rhs: str, sym: str) -> tuple[str, bool]:
    """If rhs starts with the operator symbol, strip it and return (cleaned, had_prefix)."""
    if rhs.startswith(sym):
        return rhs[len(sym):], True
    return rhs, False


def solve_one(record: dict) -> dict:
    """Attempt to solve one puzzle. Returns a result dict (always JSON-serializable)."""
    pid = record["id"]
    gold = record["answer"]
    prompt = record["prompt"]
    try:
        parsed = parse_prompt(prompt)
    except Exception as e:
        return {
            "id": pid,
            "classification": "parse_error",
            "error": str(e),
            "gold": gold,
            "predicted": None,
            "verified": False,
            "fitted_family": None,
            "fitted_per_symbol": None,
        }

    examples = parsed["examples"]
    probe_op = parsed["probe_operator"]
    probe_operands = parsed["probe_operands"]
    a_q, b_q = probe_operands

    # Group examples by operator symbol; also compute prefix-stripped variants.
    by_sym: dict[str, list[tuple[str, str, str]]] = {}
    by_sym_stripped: dict[str, list[tuple[str, str, str]]] = {}
    for ex in examples:
        a, b = ex["operands"]
        rhs = ex["rhs"]
        op = ex["operator"]
        by_sym.setdefault(op, []).append((a, b, rhs))
        # Stripped: if rhs starts with op symbol, remove it (mirrors signed_diff prefix render)
        stripped, _ = strip_symbol_prefix(rhs, op)
        by_sym_stripped.setdefault(op, []).append((a, b, stripped))

    # Per-symbol fitting (both raw and prefix-stripped)
    per_sym_fits: dict[str, list[str]] = {}
    per_sym_fits_stripped: dict[str, list[str]] = {}
    for sym, rows in by_sym.items():
        per_sym_fits[sym] = families_consistent_with(rows)
        per_sym_fits_stripped[sym] = families_consistent_with(by_sym_stripped[sym])

    # Also: "global" — a family that explains ALL examples across symbols
    all_rows = [(a, b, rhs) for sym in by_sym for (a, b, rhs) in by_sym[sym]]
    global_fits = families_consistent_with(all_rows)

    # Determine strategy
    probe_in_examples = probe_op in by_sym
    strategy = "deduce" if probe_in_examples else "guess"

    candidates_for_probe: list[str] = []
    classification = "no_fit"
    fitted_family = None
    used_prefix_strip = False
    prefix_strip_consistent_symbol = None

    if probe_in_examples:
        # Use probe-symbol's per-symbol fit
        fits = per_sym_fits[probe_op]
        if not fits:
            # Try prefix-stripped version
            fits = per_sym_fits_stripped[probe_op]
            if fits:
                used_prefix_strip = True
        candidates_for_probe = fits
        if len(fits) == 1:
            classification = "unique_fit"
            fitted_family = fits[0]
        elif len(fits) > 1:
            classification = "ambiguous_multiple_fits"
            fitted_family = fits[0]  # pick simplest by enumeration order
        else:
            classification = "no_fit"
    else:
        # Guess mode: need to deduce the rule without seeing the probe operator
        # Heuristic 1: global fit (one family explains everything)
        if global_fits:
            candidates_for_probe = global_fits
            if len(global_fits) == 1:
                classification = "unique_fit"
                fitted_family = global_fits[0]
            else:
                classification = "ambiguous_multiple_fits"
                fitted_family = global_fits[0]
        else:
            # Heuristic 2: every symbol fits some family individually with a common
            # family across all symbols
            per_sym_sets = [set(fits) for fits in per_sym_fits.values() if fits]
            if per_sym_sets:
                common = set.intersection(*per_sym_sets)
                if common:
                    candidates_for_probe = sorted(common)
                    if len(common) == 1:
                        classification = "unique_fit"
                        fitted_family = next(iter(common))
                    else:
                        classification = "ambiguous_multiple_fits"
                        fitted_family = sorted(common)[0]
                else:
                    # Heuristic 3: each symbol might have its own family;
                    # for the probe, we don't know which — record top candidates by
                    # most common per-symbol family
                    fam_counter: dict[str, int] = {}
                    for fits in per_sym_fits.values():
                        for fam in fits:
                            fam_counter[fam] = fam_counter.get(fam, 0) + 1
                    if fam_counter:
                        ranked = sorted(fam_counter.items(), key=lambda kv: -kv[1])
                        candidates_for_probe = [r[0] for r in ranked]
                        classification = "ambiguous_multiple_fits"
                        fitted_family = ranked[0][0]

    # Predict for probe
    predicted = None
    verified = False
    predictions_tried: list[tuple[str, str]] = []
    if fitted_family is not None:
        fn = CATALOG[fitted_family]
        raw_pred = safe_apply(fn, a_q, b_q)
        if raw_pred is not None:
            predictions_tried.append(("raw", raw_pred))
            # If raw matches gold, done
            if is_correct(raw_pred, gold):
                predicted = raw_pred
                verified = True
            else:
                # Try with operator-symbol prefix (signed_diff render)
                with_prefix = f"{probe_op}{raw_pred}"
                predictions_tried.append(("op_prefix", with_prefix))
                if is_correct(with_prefix, gold):
                    predicted = with_prefix
                    verified = True
                else:
                    # Try zero-pad to 2/3/4 digits
                    if raw_pred.lstrip("-").isdigit():
                        nval = int(raw_pred)
                        for width in (2, 3, 4):
                            cand = f"{nval:0{width}d}"
                            predictions_tried.append((f"zpad{width}", cand))
                            if is_correct(cand, gold):
                                predicted = cand
                                verified = True
                                break

                    if not verified:
                        # default: report raw_pred as predicted
                        predicted = raw_pred

    # If still not verified and we had multiple candidates, try them all
    if not verified and len(candidates_for_probe) > 1 and fitted_family is not None:
        for fam in candidates_for_probe:
            if fam == fitted_family:
                continue
            fn = CATALOG[fam]
            cand = safe_apply(fn, a_q, b_q)
            if cand is None:
                continue
            predictions_tried.append((f"alt:{fam}", cand))
            if is_correct(cand, gold):
                predicted = cand
                verified = True
                fitted_family = fam  # update the winning family
                break
            with_prefix = f"{probe_op}{cand}"
            predictions_tried.append((f"alt_op_prefix:{fam}", with_prefix))
            if is_correct(with_prefix, gold):
                predicted = with_prefix
                verified = True
                fitted_family = fam
                break

    # Compute "gold-reachable" diagnostic — would ANY family in the catalog
    # produce the gold answer for this probe? This tells us whether enriching
    # the candidate generator could help (vs. needing brand-new families).
    gold_reachable_by: list[str] = []
    for name, fn in CATALOG.items():
        pred = safe_apply(fn, a_q, b_q)
        if pred is None:
            continue
        if is_correct(pred, gold):
            gold_reachable_by.append(name)
        elif is_correct(f"{probe_op}{pred}", gold):
            gold_reachable_by.append(name + "+op_prefix")

    return {
        "id": pid,
        "classification": classification,
        "strategy": strategy,
        "gold": gold,
        "predicted": predicted,
        "verified": verified,
        "fitted_family": fitted_family,
        "candidates_for_probe": candidates_for_probe[:10],
        "per_symbol_fits": {k: v[:8] for k, v in per_sym_fits.items()},
        "global_fits": global_fits[:10],
        "probe_operator": probe_op,
        "probe_operator_unseen": not probe_in_examples,
        "k_examples": parsed["k_examples"],
        "used_prefix_strip": used_prefix_strip,
        "predictions_tried": predictions_tried[:20],
        "gold_reachable_by": gold_reachable_by[:10],
        "gold_reachable": bool(gold_reachable_by),
    }


def load_failed() -> list[dict]:
    rows = []
    with open(FAILED_PATH) as f:
        for line in f:
            d = json.loads(line)
            if d.get("category") == "equation_numeric_guess":
                rows.append(d)
    return rows


def main(n_workers: int = 46) -> None:
    rows = load_failed()
    print(f"Loaded {len(rows)} equation_numeric_guess failed predictions")

    t0 = time.time()
    results: list[dict] = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futures = {ex.submit(solve_one, r): r["id"] for r in rows}
        for fut in as_completed(futures):
            try:
                results.append(fut.result(timeout=120))
            except Exception as e:
                results.append({"id": futures[fut], "error": f"worker_exception: {e}",
                                "classification": "worker_error", "verified": False})

    wall = time.time() - t0
    print(f"Done in {wall:.1f}s")

    # Sort by id
    results.sort(key=lambda r: r["id"])
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"Wrote {len(results)} results to {OUT_PATH}")

    # ----- Summary stats -----
    classifications: dict[str, int] = {}
    for r in results:
        classifications[r.get("classification", "?")] = classifications.get(r.get("classification", "?"), 0) + 1
    print("\nClassification counts:")
    for k, v in sorted(classifications.items(), key=lambda kv: -kv[1]):
        print(f"  {k:30s}: {v}")

    n_verified = sum(1 for r in results if r.get("verified"))
    n_unique = sum(1 for r in results if r.get("classification") == "unique_fit")
    n_amb = sum(1 for r in results if r.get("classification") == "ambiguous_multiple_fits")
    n_nofit = sum(1 for r in results if r.get("classification") == "no_fit")
    n_fit = n_unique + n_amb
    n_gold_reachable = sum(1 for r in results if r.get("gold_reachable"))
    print(f"\nTotals:")
    print(f"  fit:                {n_fit}")
    print(f"  unique_fit:         {n_unique}")
    print(f"  ambiguous:          {n_amb}")
    print(f"  no_fit:             {n_nofit}")
    print(f"  verified (correct): {n_verified}")
    print(f"  gold-reachable*:    {n_gold_reachable}  (* some catalog family produces the gold for probe, irrespective of fit)")

    # Top families
    fam_ct: dict[str, int] = {}
    for r in results:
        f = r.get("fitted_family")
        if f and r.get("verified"):
            fam_ct[f] = fam_ct.get(f, 0) + 1
    print(f"\nTop verified families:")
    for f, n in sorted(fam_ct.items(), key=lambda kv: -kv[1])[:15]:
        print(f"  {f:30s}: {n}")

    # Sample 3 verified examples
    verified_samples = [r for r in results if r.get("verified")][:5]
    print(f"\n=== Sample verified solutions ===")
    for r in verified_samples[:5]:
        print(f"id={r['id']}  family={r['fitted_family']}  pred={r['predicted']!r}  gold={r['gold']!r}")

    # Sample 5 unverified with unique fit (potential model needed)
    unverified_unique = [r for r in results if not r.get("verified") and r.get("classification") == "unique_fit"][:5]
    if unverified_unique:
        print(f"\n=== Unique-fit but wrong prediction (rule extrapolated incorrectly) ===")
        for r in unverified_unique:
            print(f"id={r['id']}  family={r['fitted_family']}  pred={r['predicted']!r}  gold={r['gold']!r}")


if __name__ == "__main__":
    main()
