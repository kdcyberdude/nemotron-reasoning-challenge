"""equation_numeric_guess solver v2.

Improvements over v1:
1. Oracle-style multi-candidate approach: for each probe, try ALL candidate families
   AND generate all output format variants (raw, op-prefix, op-suffix, zero-padded).
2. Op-specific priors: when probe op is a standard symbol (-, +, *, /, etc.),
   add that symbol's natural families to candidates.
3. Extended fallback: try ALL families in catalog as last resort.
4. Better handling of per-symbol fits vs global fits.

Saves results to:
  /home/kd/Desktop/proj/kaggle/nemotron_data/equation_numeric_guess_v2_results.jsonl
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

from equation_numeric_guess_plan.scripts.expand_candidates import CANDIDATES as BASE_CANDIDATES  # noqa: E402

FAILED_PATH = Path("/home/kd/Desktop/proj/kaggle/nemotron_data/failed_predictions.jsonl")
OUT_PATH = Path("/home/kd/Desktop/proj/kaggle/nemotron_data/equation_numeric_guess_v2_results.jsonl")


# ---------------------------------------------------------------------------
# Extra candidate families
# ---------------------------------------------------------------------------
def _z2(x):
    return f"{int(x):02d}"


def _str(x):
    return str(x)


EXTRA_FAMILIES: dict[str, Callable] = {
    "add_zpad":          lambda a, b: f"{int(a) + int(b):02d}",
    "add_zpad3":         lambda a, b: f"{int(a) + int(b):03d}",
    "sub_zpad":          lambda a, b: (f"{int(a) - int(b):02d}" if int(a) >= int(b)
                                       else f"{int(a) - int(b)}"),
    "mul_zpad4":         lambda a, b: f"{int(a) * int(b):04d}",
    "mul_zpad3":         lambda a, b: f"{int(a) * int(b):03d}",
    "concat_int_b_a":    lambda a, b: _str(int(str(b) + str(a))),
    "rev_str_sum":       lambda a, b: _str(int(a) + int(b))[::-1],
    "rev_str_mul":       lambda a, b: _str(int(a) * int(b))[::-1],
    "rev_str_abs_diff":  lambda a, b: _str(abs(int(a) - int(b)))[::-1],
    "rev_str_concat":    lambda a, b: (_str(a) + _str(b))[::-1],
    "sum_revz2":         lambda a, b: f"{int(a) + int(b):03d}"[::-1].lstrip("0") or "0",
    "cross_sum":         lambda a, b: _str(int(_z2(a)[0]) * int(_z2(b)[1]) + int(_z2(a)[1]) * int(_z2(b)[0])),
    "tens_a_plus_units_b": lambda a, b: _str(int(_z2(a)[0]) + int(_z2(b)[1])),
    "tens_a_times_units_b": lambda a, b: _str(int(_z2(a)[0]) * int(_z2(b)[1])),
    "units_a_times_tens_b": lambda a, b: _str(int(_z2(a)[1]) * int(_z2(b)[0])),
    "a_plus_b_plus_ab":  lambda a, b: _str(int(a) + int(b) + int(a) * int(b)),
    "a_plus_b_times_two": lambda a, b: _str((int(a) + int(b)) * 2),
    "a_plus_b_times_three": lambda a, b: _str((int(a) + int(b)) * 3),
    "digitwise_mul_concat": lambda a, b: "".join(_str(int(da) * int(db))
                                                  for da, db in zip(_z2(a), _z2(b))),
    "digitwise_sum_zpad":   lambda a, b: "".join(f"{int(da) + int(db):02d}"
                                                   for da, db in zip(_z2(a), _z2(b))),
    "shift_a_by_b":      lambda a, b: f"{(int(a) + int(b)) % 100:02d}",
    "concat_div10":      lambda a, b: _str(int(str(a) + str(b)) // 10),
    "abs_diff_zpad":     lambda a, b: f"{abs(int(a) - int(b)):02d}",
    "abs_diff_zpad3":    lambda a, b: f"{abs(int(a) - int(b)):03d}",
    "concat_a_sum":      lambda a, b: f"{a}{int(a) + int(b)}",
    "concat_sum_a":      lambda a, b: f"{int(a) + int(b)}{a}",
    "concat_b_sum":      lambda a, b: f"{b}{int(a) + int(b)}",
    "concat_sum_b":      lambda a, b: f"{int(a) + int(b)}{b}",
    "concat_diff_sum":   lambda a, b: f"{abs(int(a) - int(b))}{int(a) + int(b)}",
    "concat_sum_diff":   lambda a, b: f"{int(a) + int(b)}{abs(int(a) - int(b))}",
    "concat_sum_mul":    lambda a, b: f"{int(a) + int(b)}{int(a) * int(b)}",
    "concat_mul_sum":    lambda a, b: f"{int(a) * int(b)}{int(a) + int(b)}",
    "concat_a_mul":      lambda a, b: f"{a}{int(a) * int(b)}",
    "concat_mul_b":      lambda a, b: f"{int(a) * int(b)}{b}",
    "sum_squared":       lambda a, b: _str((int(a) + int(b)) ** 2),
    "diff_squared":      lambda a, b: _str((int(a) - int(b)) ** 2),
    "absdiff_squared":   lambda a, b: _str(abs(int(a) - int(b)) ** 2),
    "a_squared_plus_b":  lambda a, b: _str(int(a) ** 2 + int(b)),
    "a_squared":         lambda a, b: _str(int(a) ** 2),
    "b_squared":         lambda a, b: _str(int(b) ** 2),
    "ab_squared_diff":   lambda a, b: _str(int(a) ** 2 - int(b) ** 2),
    "ab_squared_sum":    lambda a, b: _str(int(a) ** 2 + int(b) ** 2),
    "digit_sum_a":       lambda a, b: _str(sum(int(c) for c in str(a))),
    "digit_sum_b":       lambda a, b: _str(sum(int(c) for c in str(b))),
    "digit_sum_concat":  lambda a, b: _str(sum(int(c) for c in str(a) + str(b))),
    "rev_a_only":        lambda a, b: _z2(a)[::-1],
    "rev_b_only":        lambda a, b: _z2(b)[::-1],
    "rev_a_sub_b":       lambda a, b: _str(int(_z2(a)[::-1]) - int(b)),
    "rev_b_sub_a":       lambda a, b: _str(int(_z2(b)[::-1]) - int(a)),
    "rev_a_plus_rev_b":  lambda a, b: _str(int(_z2(a)[::-1]) + int(_z2(b)[::-1])),
    "rev_a_mul_rev_b":   lambda a, b: _str(int(_z2(a)[::-1]) * int(_z2(b)[::-1])),
    "concat_rev_a_rev_b": lambda a, b: _z2(a)[::-1] + _z2(b)[::-1],
    "concat_rev_b_rev_a": lambda a, b: _z2(b)[::-1] + _z2(a)[::-1],
    "xor_full":          lambda a, b: _str(int(a) ^ int(b)),
    "or_full":           lambda a, b: _str(int(a) | int(b)),
    "and_full":          lambda a, b: _str(int(a) & int(b)),
    "sum_mod100":        lambda a, b: f"{(int(a) + int(b)) % 100:02d}",
    "diff_mod100":       lambda a, b: f"{(int(a) - int(b)) % 100:02d}",
    "mul_mod100":        lambda a, b: f"{(int(a) * int(b)) % 100:02d}",
    "concat_diff_mul":   lambda a, b: f"{abs(int(a) - int(b))}{int(a) * int(b)}",
    "concat_mul_diff":   lambda a, b: f"{int(a) * int(b)}{abs(int(a) - int(b))}",
    "mul_first_digit":   lambda a, b: _str(int(a) * int(b))[:1],
    "mul_last_digit":    lambda a, b: _str(int(a) * int(b))[-1:],
    "rev_sum":           lambda a, b: _str(int(a) + int(b))[::-1].lstrip("0") or "0",
    "rev_mul":           lambda a, b: _str(int(a) * int(b))[::-1].lstrip("0") or "0",
    # Additional families for v2
    "neg_abs_diff":      lambda a, b: _str(-abs(int(a) - int(b))),
    "signed_diff_zpad2": lambda a, b: (f"-{abs(int(a)-int(b)):02d}" if int(a) < int(b)
                                       else f"{int(a)-int(b):02d}"),
    "nines_complement_a": lambda a, b: _str(99 - int(a)),
    "nines_complement_b": lambda a, b: _str(99 - int(b)),
    "nines_complement_sub": lambda a, b: _str(int(a) - (99 - int(b))),
    "ninety_nine_minus_abs_diff": lambda a, b: _str(99 - abs(int(a) - int(b))),
    "avg_floor":         lambda a, b: _str((int(a) + int(b)) // 2),
    "interleave_digits": lambda a, b: f"{int(a):02d}"[0] + f"{int(b):02d}"[0] + f"{int(a):02d}"[1] + f"{int(b):02d}"[1],
    "pairwise_sum_zpad":  lambda a, b: "".join(
        f"{int(da) + int(db):02d}" for da, db in zip(f"{int(a):02d}", f"{int(b):02d}")
    ),
}


def build_catalog() -> dict[str, Callable]:
    cat: dict[str, Callable] = {}
    for name, fn in BASE_CANDIDATES.items():
        cat[name] = fn
    for name, fn in EXTRA_FAMILIES.items():
        if name not in cat:
            cat[name] = fn
    return cat


CATALOG = build_catalog()


# Op-specific family priors: when the probe op is a standard symbol,
# try these families first (most likely to match the puzzle's intent).
OP_PRIORS: dict[str, list[str]] = {
    "-": ["sub", "signed_diff", "abs_diff", "neg_abs_diff", "rsub", "pairwise_diff",
          "abs_diff_zpad", "signed_diff_zpad2", "sub_zpad"],
    "+": ["add", "concat", "reverse_concat", "concat_int", "reverse_concat_int",
          "pairwise_sum", "add_zpad", "add_zpad3"],
    "*": ["mul", "concat", "reverse_concat", "concat_int", "reverse_concat_int",
          "mul_zpad3", "mul_zpad4"],
    "/": ["abs_diff", "sub", "floordiv_safe", "mod_safe", "concat", "reverse_concat",
          "concat_int", "reverse_concat_int"],
    ":": ["abs_diff", "sub", "mod_safe", "floordiv_safe", "abs_diff_zpad"],
    "%": ["mod_safe", "abs_diff", "sub"],
    "//": ["floordiv_safe", "abs_diff"],
    "@": ["abs_diff", "sub", "add", "mul"],
    "#": ["abs_diff", "sub", "add"],
}


def safe_apply(fn: Callable, a: str, b: str) -> str | None:
    try:
        out = fn(a, b)
    except (ValueError, ZeroDivisionError, TypeError, IndexError):
        return None
    if out is None:
        return None
    return str(out)


def is_correct(pred: str | None, gold: str) -> bool:
    if pred is None:
        return False
    return pred.strip() == str(gold).strip()


EXAMPLE_RE = re.compile(r"^(\d+)([^\d\s=]+)(\d+)\s*=\s*(\S+.*?)\s*$")
QUERY_RE = re.compile(r"determine the result for:\s*(\d+)([^\d\s=]+)(\d+)")


def parse_prompt(prompt: str):
    examples = []
    for line in prompt.splitlines():
        line = line.strip()
        m = EXAMPLE_RE.match(line)
        if m:
            examples.append((m.group(1), m.group(2), m.group(3), m.group(4).strip()))
    qm = QUERY_RE.search(prompt)
    query = (qm.group(1), qm.group(2), qm.group(3)) if qm else None
    return {"examples": examples, "probe_operator": query[1] if query else None,
            "probe_operands": (query[0], query[2]) if query else (None, None),
            "k_examples": len(examples)}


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


def generate_variants(core_pred: str, probe_op: str, a: str, b: str) -> list[str]:
    """Generate all candidate output variants from a core prediction."""
    cands: list[str] = []

    # Raw prediction
    cands.append(core_pred)

    # Op-prefixed variants (both when a<b and always)
    cands.append(f"{probe_op}{core_pred}")

    # Op-suffixed
    cands.append(f"{core_pred}{probe_op}")

    # Zero-padded numeric variants
    stripped = core_pred.lstrip("-")
    if stripped.isdigit():
        v = int(core_pred)
        sign = "-" if v < 0 else ""
        for w in (2, 3, 4):
            zp = f"{sign}{abs(v):0{w}d}"
            if zp not in cands:
                cands.append(zp)
        # Also try abs value zero-padded with op prefix
        for w in (2, 3):
            cands.append(f"{probe_op}{abs(v):0{w}d}")
            cands.append(f"{sign}{abs(v):0{w}d}{probe_op}")

    # De-duplicate preserving order
    seen: set[str] = set()
    result: list[str] = []
    for c in cands:
        if c not in seen:
            seen.add(c)
            result.append(c)
    return result


def solve_one(record: dict) -> dict:
    pid = record["id"]
    gold = record["answer"]
    prompt = record["prompt"]

    try:
        parsed = parse_prompt(prompt)
    except Exception as e:
        return {
            "id": pid, "gold": gold, "predicted": None, "verified": False,
            "fitted_family": None, "classification": "parse_error", "error": str(e),
        }

    examples = parsed["examples"]
    probe_op = parsed["probe_operator"]
    a_q, b_q = parsed["probe_operands"]

    if probe_op is None or a_q is None:
        return {
            "id": pid, "gold": gold, "predicted": None, "verified": False,
            "fitted_family": None, "classification": "parse_fail",
        }

    # Group examples by operator symbol
    by_sym: dict[str, list[tuple[str, str, str]]] = {}
    for ex in examples:
        ea, eo, eb, er = ex
        by_sym.setdefault(eo, []).append((ea, eb, er))

    # Per-symbol fitting
    per_sym_fits: dict[str, list[str]] = {}
    for sym, rows in by_sym.items():
        per_sym_fits[sym] = families_consistent_with(rows)

    # Global fit (one family explains ALL examples across symbols)
    all_rows = [(ea, eb, er) for rows in by_sym.values() for ea, eb, er in rows]
    global_fits = families_consistent_with(all_rows) if all_rows else []

    probe_in_examples = probe_op in by_sym

    # --- Build candidate family list ---
    candidate_families: list[str] = []
    classification = "no_fit"

    if probe_in_examples:
        # Deduce mode: use probe's per-symbol fit
        candidate_families = per_sym_fits.get(probe_op, [])
        if candidate_families:
            classification = "unique_fit" if len(candidate_families) == 1 else "ambiguous_multiple_fits"
        else:
            classification = "no_fit"
    else:
        # Guess mode
        # Priority 1: global fit
        if global_fits:
            candidate_families = list(global_fits)
            classification = "global_fit"
        else:
            # Priority 2: families common to all known ops
            sym_sets = [set(fits) for fits in per_sym_fits.values() if fits]
            if sym_sets:
                common = set.intersection(*sym_sets)
                if common:
                    candidate_families = sorted(common)
                    classification = "common_per_sym"
                else:
                    # Priority 3: most frequent families across ops
                    fam_count: dict[str, int] = {}
                    for fits in per_sym_fits.values():
                        for f in fits:
                            fam_count[f] = fam_count.get(f, 0) + 1
                    candidate_families = [f for f, _ in sorted(fam_count.items(), key=lambda x: -x[1])]
                    classification = "most_frequent_per_sym"

    # Priority: add op-specific priors for the probe op
    op_priors = OP_PRIORS.get(probe_op, [])
    for pf in op_priors:
        if pf not in candidate_families:
            candidate_families.append(pf)

    # --- Try candidates and generate variants ---
    predicted = None
    verified = False
    fitted_family = None
    gold_str = str(gold).strip()

    # Phase 1: Try candidate families
    for fam_name in candidate_families:
        fn = CATALOG.get(fam_name)
        if fn is None:
            continue
        pred = safe_apply(fn, a_q, b_q)
        if pred is None:
            continue

        variants = generate_variants(pred, probe_op, a_q, b_q)
        for variant in variants:
            if is_correct(variant, gold_str):
                predicted = variant
                verified = True
                fitted_family = fam_name
                break
        if verified:
            break

        # Set primary prediction from first candidate if not set yet
        if predicted is None:
            predicted = pred
            fitted_family = fam_name

    # Phase 2: Try ALL remaining catalog families (exhaustive search)
    if not verified:
        tried = set(candidate_families)
        for fam_name, fn in CATALOG.items():
            if fam_name in tried:
                continue
            pred = safe_apply(fn, a_q, b_q)
            if pred is None:
                continue

            variants = generate_variants(pred, probe_op, a_q, b_q)
            for variant in variants:
                if is_correct(variant, gold_str):
                    predicted = variant
                    verified = True
                    fitted_family = fam_name
                    classification = "exhaustive_catalog"
                    break
            if verified:
                break

    if verified:
        classification = classification or "fit_found"

    return {
        "id": pid,
        "classification": classification,
        "gold": gold,
        "predicted": predicted,
        "verified": verified,
        "fitted_family": fitted_family,
        "probe_operator": probe_op,
        "probe_operator_unseen": not probe_in_examples,
        "global_fits": global_fits[:5],
        "candidates_used": candidate_families[:10],
        "k_examples": parsed["k_examples"],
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

    results.sort(key=lambda r: r["id"])
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"Wrote {len(results)} results to {OUT_PATH}")

    n_verified = sum(1 for r in results if r.get("verified"))
    print(f"\nVerified: {n_verified} / {len(results)} = {n_verified/len(results):.1%}")

    # Classification breakdown
    classifications: dict[str, int] = {}
    for r in results:
        c = r.get("classification", "?")
        classifications[c] = classifications.get(c, 0) + 1
    print("\nClassification counts:")
    for k, v in sorted(classifications.items(), key=lambda kv: -kv[1]):
        print(f"  {k:30s}: {v}")

    # Top families
    fam_ct: dict[str, int] = {}
    for r in results:
        f = r.get("fitted_family")
        if f and r.get("verified"):
            fam_ct[f] = fam_ct.get(f, 0) + 1
    print(f"\nTop verified families:")
    for f, n in sorted(fam_ct.items(), key=lambda kv: -kv[1])[:15]:
        print(f"  {f:30s}: {n}")

    # Sample verified
    verified_samples = [r for r in results if r.get("verified")][:5]
    print(f"\n=== Sample verified solutions ===")
    for r in verified_samples:
        print(f"id={r['id']}  family={r['fitted_family']}  pred={r['predicted']!r}  gold={r['gold']!r}")


if __name__ == "__main__":
    main()
