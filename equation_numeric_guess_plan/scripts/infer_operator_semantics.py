"""Infer the semantic family of each operator symbol from train.csv evidence.

For every observed operator, collect every `(a, b, rhs)` tuple where it appears
as the operator in an example equation, then test a battery of candidate
operations and report the family that explains the most tuples.

This produces `data/grammar_seed.json` as Phase 0's deliverable.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
CLASSIFIED = REPO / "equation_numeric_guess_plan/data/train_classified.parquet"
OUT = REPO / "equation_numeric_guess_plan/data/grammar_seed.json"


# ============================================================================
# Candidate operation library — each maps (int, int) -> str (or None if N/A).
# Each candidate must return a string for exact RHS comparison.
# ============================================================================
def _to_str(x) -> str:
    return str(x)


CANDIDATES = {
    # Concatenation family
    "concat":            lambda a, b: str(a) + str(b),                    # "06" + "67" = "0667"
    "concat_int":        lambda a, b: _to_str(int(str(a) + str(b))),      # "0667" → "667"
    "reverse_concat":    lambda a, b: str(b) + str(a),                    # "67" + "06" = "6706"
    "reverse_concat_int": lambda a, b: _to_str(int(str(b) + str(a))),

    # Digit-wise concat (a_str_reversed + b_str_reversed)
    "concat_reverse_a":  lambda a, b: str(a)[::-1] + str(b),
    "concat_reverse_b":  lambda a, b: str(a) + str(b)[::-1],
    "concat_both_rev":   lambda a, b: str(a)[::-1] + str(b)[::-1],

    # Plain arithmetic
    "add":               lambda a, b: _to_str(int(a) + int(b)),
    "sub":               lambda a, b: _to_str(int(a) - int(b)),
    "rsub":              lambda a, b: _to_str(int(b) - int(a)),
    "mul":               lambda a, b: _to_str(int(a) * int(b)),
    "floordiv_safe":     lambda a, b: _to_str(int(a) // int(b)) if int(b) != 0 else None,
    "mod_safe":          lambda a, b: _to_str(int(a) % int(b)) if int(b) != 0 else None,
    "abs_diff":          lambda a, b: _to_str(abs(int(a) - int(b))),

    # Digit operations
    "digit_xor":         lambda a, b: _to_str(int(a) ^ int(b)),
    "digit_or":          lambda a, b: _to_str(int(a) | int(b)),
    "digit_and":         lambda a, b: _to_str(int(a) & int(b)),
    "sum_mod10":         lambda a, b: _to_str((int(a) + int(b)) % 10),
    "diff_mod10":        lambda a, b: _to_str((int(a) - int(b)) % 10),

    # Digit-pairwise (assume 2-digit operands)
    "pairwise_sum":      lambda a, b: "".join(
                            str((int(da) + int(db)) % 10) for da, db in zip(str(a).zfill(2), str(b).zfill(2))
                         ),
    "pairwise_diff":     lambda a, b: "".join(
                            str(abs(int(da) - int(db))) for da, db in zip(str(a).zfill(2), str(b).zfill(2))
                         ),
    "pairwise_xor":      lambda a, b: "".join(
                            str(int(da) ^ int(db)) for da, db in zip(str(a).zfill(2), str(b).zfill(2))
                         ),

    # Concat-add / concat-sub combinations
    "concat_then_add":   lambda a, b: _to_str(int(str(a) + str(b)) + int(a) + int(b)),
    "sum_concat":        lambda a, b: str(int(a) + int(b)),       # often same as add but kept distinct for clarity

    # Digit reverse (interpreted as reverse digits of single operand for unary-ish)
    "reverse_a":         lambda a, b: str(a)[::-1],
    "reverse_b":         lambda a, b: str(b)[::-1],

    # Identity (kept for sanity-check)
    "a_only":            lambda a, b: str(a),
    "b_only":            lambda a, b: str(b),
}


def evaluate_candidate(name: str, tuples: list[tuple[str, str, str]]) -> tuple[int, int]:
    """Return (n_match, n_total) for the named candidate on these tuples."""
    fn = CANDIDATES[name]
    n_match = 0
    for a, b, rhs in tuples:
        try:
            pred = fn(a, b)
        except (ValueError, ZeroDivisionError):
            continue
        if pred is None:
            continue
        if pred == rhs:
            n_match += 1
    return n_match, len(tuples)


def main() -> None:
    df = pd.read_parquet(CLASSIFIED)

    # Gather (a, b, rhs) tuples per operator from EXAMPLE block (not probes).
    by_op: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for examples in df["examples_json"]:
        for ex in examples:
            a, b = ex["operands"]
            by_op[ex["operator"]].append((a, b, ex["rhs"]))

    # Also probe-side tuples (only for deduce; gold answer is the rhs of probe)
    for _, row in df.iterrows():
        if row["subtype"] != "deduce":
            continue
        a, b = row["probe_operands"]
        by_op[row["probe_operator"]].append((a, b, row["answer"]))

    summary: dict[str, dict] = {}
    for op, tuples in sorted(by_op.items(), key=lambda kv: -len(kv[1])):
        scores = []
        for name in CANDIDATES:
            n_match, n_total = evaluate_candidate(name, tuples)
            scores.append((name, n_match, n_total))
        scores.sort(key=lambda x: -x[1])
        top = [s for s in scores if s[1] > 0][:5]
        summary[op] = {
            "n_tuples": len(tuples),
            "top_candidates": [{"family": n, "n_match": k, "n_total": t, "match_rate": k / t if t else 0} for n, k, t in top],
            "best_family": top[0][0] if top else None,
            "best_match_rate": top[0][1] / top[0][2] if top and top[0][2] else 0,
        }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2))

    print(f"wrote {OUT}")
    print()
    print(f"{'op':>6} {'n':>5} {'best_family':>25} {'rate':>6}")
    print("-" * 55)
    for op, info in sorted(summary.items(), key=lambda kv: -kv[1]["n_tuples"]):
        print(f"{op!r:>6} {info['n_tuples']:>5} {info['best_family']!s:>25} {info['best_match_rate']:>6.2%}")


if __name__ == "__main__":
    main()
