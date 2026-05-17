"""\\boxed{} extractor + numeric-or-string comparator + Wilson 95% CI scorer.

Mirrors nemotron_inference_home.py:172 matcher logic. No scipy dep.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Iterable


def extract_boxed(text: str) -> str | None:
    """Return the contents of the LAST \\boxed{...} in `text`.

    Takes everything on the same line as the last \\boxed{ and strips one
    trailing '}'. This correctly handles answers that themselves contain or
    start with '}' (e.g. equation_numeric_deduce uses '}' as a unary-minus
    prefix), which the previous brace-balanced approach incorrectly zeroed out.

    Returns None if no \\boxed{ found.
    """
    needle = r"\boxed{"
    idx = text.rfind(needle)
    if idx < 0:
        return None
    line = text[idx + len(needle):].split('\n', 1)[0]
    close = line.rfind('}')
    result = line[:close].strip() if close != -1 else line.strip()
    return result or None


def _try_float(s: str) -> float | None:
    try:
        return float(s.strip())
    except (ValueError, TypeError):
        return None


def _normalise_string(s: str) -> str:
    return " ".join(s.lower().strip().split())


def compare(candidate: str, gold: str, tol: float = 1e-6) -> bool:
    """Numeric equality with tolerance if BOTH parse as floats; else string equality (lowercased, whitespace-normalised)."""
    if candidate is None or gold is None:
        return False
    cf, gf = _try_float(candidate), _try_float(gold)
    if cf is not None and gf is not None:
        return math.isclose(cf, gf, abs_tol=tol, rel_tol=tol)
    return _normalise_string(candidate) == _normalise_string(gold)


def wilson_ci(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score 95% confidence interval (z=1.96 by default).

    Edge cases: total=0 → (0, 0); successes=0 → lower bound is exactly 0.
    """
    if total == 0:
        return 0.0, 0.0
    p = successes / total
    z2 = z * z
    denom = 1 + z2 / total
    centre = (p + z2 / (2 * total)) / denom
    margin = (z * math.sqrt(p * (1 - p) / total + z2 / (4 * total * total))) / denom
    lo = max(0.0, centre - margin)
    hi = min(1.0, centre + margin)
    if successes == 0:
        lo = 0.0
    if successes == total:
        hi = 1.0
    return lo, hi


def score_split(rows: Iterable[dict]) -> dict:
    """Score a list of rows with fields {id, category, answer, model_output}.

    Returns {overall: {correct, total, accuracy, wilson_lo, wilson_hi},
             by_category: {<cat>: {...}}}
    """
    by_cat_correct: dict[str, int] = defaultdict(int)
    by_cat_total: dict[str, int] = defaultdict(int)
    overall_correct = 0
    overall_total = 0
    for row in rows:
        cat = row["category"]
        gold = row["answer"]
        candidate = extract_boxed(row.get("model_output", "") or "")
        ok = candidate is not None and compare(candidate, gold)
        by_cat_total[cat] += 1
        overall_total += 1
        if ok:
            by_cat_correct[cat] += 1
            overall_correct += 1
    o_lo, o_hi = wilson_ci(overall_correct, overall_total)
    return {
        "overall": {
            "correct": overall_correct,
            "total": overall_total,
            "accuracy": overall_correct / overall_total if overall_total else 0.0,
            "wilson_lo": o_lo,
            "wilson_hi": o_hi,
        },
        "by_category": {
            cat: {
                "correct": by_cat_correct[cat],
                "total": by_cat_total[cat],
                "accuracy": by_cat_correct[cat] / by_cat_total[cat] if by_cat_total[cat] else 0.0,
                "wilson_lo": wilson_ci(by_cat_correct[cat], by_cat_total[cat])[0],
                "wilson_hi": wilson_ci(by_cat_correct[cat], by_cat_total[cat])[1],
            }
            for cat in by_cat_total
        },
    }
