"""
ensemble_v3.py — Three-layer ensemble for cryptarithm puzzles.

Layer 1 (base): Keep final_ensemble_v2.jsonl predictions as-is.
  - v2 already applies best-fit voting across v5/v8/v10/v11 runs.

Layer 2 (CSP extension): For pred=None cases where fit_count>0 (meaning the
  solver found a digit mapping + op_rule_map from the examples, but couldn't
  predict the question answer because the question uses a symbol not seen in
  training examples):
  - Enumerate possible digit assignments for unknown question-input symbols
    (up to 2 unknown symbols → ≤10^2 = 100 candidates).
  - For each candidate, apply the known rule function, convert output digits to
    symbols via the extended mapping.
  - If exactly one unique prediction is produced across all candidates, emit it.

Layer 3 (vote fill): For still-unanswered pred=None cases, collect non-None
  predictions from all v2–v11 solver runs and pick by weighted vote:
    v10, v11 → weight 4
    v5, v8   → weight 3
    v4, v7   → weight 2
    v2, v3, v6 → weight 1

Baseline (ensemble_v2): 165/758 verified from failed predictions.
Expected: ~185/758 (+20).
"""

from __future__ import annotations

import json
import os
import sys
from itertools import product as iproduct
from pathlib import Path

# ── paths ────────────────────────────────────────────────────────────────────
HERE = Path(__file__).parent
DATA_DIR = HERE  # same directory

ALL_CRYPTO = DATA_DIR / "all_cryptarithm.jsonl"
ENS_V2 = DATA_DIR / "final_ensemble_v2.jsonl"
FAILED_PREDS = DATA_DIR.parent / "failed_predictions.jsonl"
OUT_FILE = DATA_DIR / "ensemble_v3.jsonl"

SOLVER_PRED_FILES = {
    "v2":  DATA_DIR / "solver_v2_predictions.jsonl",
    "v3":  DATA_DIR / "solver_v3_predictions.jsonl",
    "v4":  DATA_DIR / "solver_v4_predictions.jsonl",
    "v5":  DATA_DIR / "solver_v5_predictions.jsonl",
    "v6":  DATA_DIR / "solver_v6_predictions.jsonl",
    "v7":  DATA_DIR / "solver_v7_predictions.jsonl",
    "v8":  DATA_DIR / "solver_v8_predictions.jsonl",
    "v10": DATA_DIR / "solver_v10_predictions.jsonl",
    "v11": DATA_DIR / "solver_v11_predictions.jsonl",
}

VOTE_WEIGHTS = {
    "v11": 4, "v10": 4,
    "v8":  3, "v5":  3,
    "v4":  2, "v7":  2,
    "v2":  1, "v3":  1, "v6": 1,
}

# ── import rule functions from solver_v7 ────────────────────────────────────
sys.path.insert(0, str(HERE))
from solver_v7 import RULE_NAMES, RULE_FUNCS  # noqa: E402

RULE_FN_MAP: dict[str, object] = dict(zip(RULE_NAMES, RULE_FUNCS))


# ── helpers ──────────────────────────────────────────────────────────────────

def load_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(l) for l in f]


def csp_predict(
    question: str,
    mapping: dict[str, int],
    op_map: dict[str, str],
) -> str | None:
    """
    Try to predict the answer for `question` given a digit mapping and op-rule map.

    question: 5-char string  l0 l1 op r0 r1
    mapping:  symbol -> digit  (from training examples)
    op_map:   op_symbol -> rule_name

    Returns a unique predicted answer string, or None if ambiguous/impossible.
    """
    if len(question) != 5:
        return None

    l0, l1, op_sym, r0, r1 = question[0], question[1], question[2], question[3], question[4]

    # Must have a known rule for this operator
    if op_sym not in op_map:
        return None

    rule_name = op_map[op_sym]
    fn = RULE_FN_MAP.get(rule_name)
    if fn is None:
        return None

    # Identify input symbols missing from mapping
    in_syms = [l0, l1, r0, r1]
    missing_chars = list(dict.fromkeys(c for c in in_syms if c not in mapping))
    n_miss = len(missing_chars)

    if n_miss > 2:
        # Too many unknowns → skip (too expensive / ambiguous)
        return None

    # Enumerate digit assignments for missing input symbols
    valid_preds: set[str] = set()

    for assignment in iproduct(range(10), repeat=n_miss):
        # Require distinct digits for distinct missing chars
        if n_miss > 0 and len(set(assignment)) != n_miss:
            continue

        # Build extended mapping
        temp_map = dict(mapping)
        for char, digit in zip(missing_chars, assignment):
            temp_map[char] = digit

        # No digit collisions allowed
        all_digits = list(temp_map.values())
        if len(all_digits) != len(set(all_digits)):
            continue

        d0 = temp_map.get(l0)
        d1 = temp_map.get(l1)
        d3 = temp_map.get(r0)
        d4 = temp_map.get(r1)
        if None in (d0, d1, d3, d4):
            continue

        result = fn(d0, d1, d3, d4, op_sym)
        if result is None:
            continue

        # Convert result digits back to symbols via extended mapping
        inv = {v: k for k, v in temp_map.items()}
        pred_syms: list[str] = []
        ok = True
        for dv in result:
            sym = inv.get(dv)
            if sym is None:
                ok = False
                break
            pred_syms.append(sym)

        if ok:
            valid_preds.add("".join(pred_syms))

    # Only emit if unambiguous
    if len(valid_preds) == 1:
        return next(iter(valid_preds))
    return None


def weighted_vote(preds_by_source: dict[str, str | None]) -> str | None:
    """Pick the prediction with highest total weight; None if no votes."""
    vote: dict[str, float] = {}
    for src, pred in preds_by_source.items():
        if pred is None:
            continue
        w = VOTE_WEIGHTS.get(src, 1)
        vote[pred] = vote.get(pred, 0) + w
    if not vote:
        return None
    return max(vote, key=lambda p: vote[p])


# ── main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    # 1. Load data
    print("Loading data...")
    all_problems = {r["id"]: r for r in load_jsonl(ALL_CRYPTO)}
    ens_v2 = {r["id"]: r for r in load_jsonl(ENS_V2)}
    failed_ids = {json.loads(l)["id"] for l in open(FAILED_PREDS)}

    # Load all solver predictions
    solver_preds: dict[str, dict[str, str | None]] = {}  # ver -> {id -> pred}
    for ver, path in SOLVER_PRED_FILES.items():
        if path.exists():
            solver_preds[ver] = {r["id"]: r.get("prediction") for r in load_jsonl(path)}
        else:
            print(f"  WARNING: {path} not found, skipping")
            solver_preds[ver] = {}

    # 2. Build ensemble_v3
    results: list[dict] = []
    stats = {
        "layer1_v2": 0,          # kept v2 prediction directly
        "layer2_csp": 0,         # CSP filled a None from v2
        "layer3_vote": 0,        # vote filled a remaining None
        "still_none": 0,         # no prediction found
        "verified": 0,
        "failed_verified": 0,    # verified within the failed subset
    }

    for pid, rec in ens_v2.items():
        gold = rec.get("gold") or rec.get("answer")
        category = rec.get("category", "")
        v2_pred = rec.get("prediction")

        # ── Layer 1: keep v2 if present ──────────────────────────────────
        if v2_pred is not None:
            final_pred = v2_pred
            strategy = "v2"
            stats["layer1_v2"] += 1
        else:
            # ── Layer 2: CSP extension ────────────────────────────────────
            fit_count = rec.get("fit_count", 0)
            mapping = rec.get("mapping")
            op_map = rec.get("op_map")
            csp_pred = None

            if fit_count > 0 and mapping is not None and op_map is not None:
                prob = all_problems.get(pid)
                if prob is not None:
                    q = prob.get("question", "")
                    csp_pred = csp_predict(q, mapping, op_map)

            if csp_pred is not None:
                final_pred = csp_pred
                strategy = "csp"
                stats["layer2_csp"] += 1
            else:
                # ── Layer 3: weighted vote fill ───────────────────────────
                preds_by_src = {ver: solver_preds[ver].get(pid)
                                for ver in solver_preds}
                vote_pred = weighted_vote(preds_by_src)

                if vote_pred is not None:
                    final_pred = vote_pred
                    strategy = "vote_fill"
                    stats["layer3_vote"] += 1
                else:
                    final_pred = None
                    strategy = "none"
                    stats["still_none"] += 1

        verified = (final_pred is not None and final_pred == gold)
        if verified:
            stats["verified"] += 1
            if pid in failed_ids:
                stats["failed_verified"] += 1

        results.append({
            "id": pid,
            "category": category,
            "prediction": final_pred,
            "gold": gold,
            "verified": verified,
            "strategy": strategy,
        })

    # 3. Write output
    print(f"Writing {len(results)} records to {OUT_FILE}")
    with open(OUT_FILE, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    # 4. Print statistics
    total = len(results)
    in_failed = sum(1 for r in results if r["id"] in failed_ids)
    print()
    print("=" * 60)
    print(f"Total:                  {total}")
    print(f"  Layer1 (v2 kept):     {stats['layer1_v2']}")
    print(f"  Layer2 (CSP fill):    {stats['layer2_csp']}")
    print(f"  Layer3 (vote fill):   {stats['layer3_vote']}")
    print(f"  No prediction:        {stats['still_none']}")
    print()
    print(f"Verified (all):         {stats['verified']}/{total} "
          f"({100*stats['verified']/total:.1f}%)")
    print()
    print(f"From failed predictions subset: "
          f"{stats['failed_verified']}/{in_failed} verified")
    print(f"Improvement over ensemble_v2:   "
          f"+{stats['failed_verified'] - 165}  (baseline 165/758)")
    print("=" * 60)

    # Strategy breakdown within failed subset
    from collections import Counter
    strat_counts = Counter(r["strategy"] for r in results if r["id"] in failed_ids)
    strat_verified = Counter(r["strategy"] for r in results
                             if r["id"] in failed_ids and r["verified"])
    print()
    print("Strategy breakdown (failed subset):")
    for s in ["v2", "csp", "vote_fill", "none"]:
        n = strat_counts.get(s, 0)
        v = strat_verified.get(s, 0)
        pct = f"{100*v/n:.1f}%" if n > 0 else "n/a"
        print(f"  {s:12s}: {n:4d} total,  {v:4d} verified  ({pct})")


if __name__ == "__main__":
    main()
