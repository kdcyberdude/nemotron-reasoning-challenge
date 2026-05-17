"""Boxed-answer extraction + Wilson 95 % CI scoring for equation_numeric eval."""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Iterable

def extract_boxed(text: str | None) -> str | None:
    """Return the content of the LAST `\\boxed{...}` in *text*, or None.

    Takes the answer on the same line as the last \\boxed{ and strips one
    trailing '}', correctly handling answers that start with '}' (e.g.
    equation_numeric_deduce uses '}' as a unary-minus prefix).
    """
    if not text:
        return None
    needle = r"\boxed{"
    idx = text.rfind(needle)
    if idx == -1:
        return None
    line = text[idx + len(needle):].split('\n', 1)[0]
    close = line.rfind('}')
    result = line[:close].strip() if close != -1 else line.strip()
    return result or None


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    z2 = z * z
    denom = 1 + z2 / n
    centre = (p + z2 / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def score_split(preds: Iterable[dict]) -> dict:
    """Aggregate predictions. Each dict needs 'pred' and 'gold' keys.

    Optional keys used for breakdown: 'operator' (default '<unknown>').
    """
    preds = list(preds)
    n_total = len(preds)
    n_correct = sum(1 for p in preds if str(p["pred"]).strip() == str(p["gold"]).strip())
    acc = n_correct / n_total if n_total else 0.0
    lo, hi = wilson_ci(n_correct, n_total)

    by_op: dict[str, list[dict]] = defaultdict(list)
    for p in preds:
        op = p.get("operator", "<unknown>")
        by_op[op].append(p)

    per_op: dict[str, dict] = {}
    for op, items in by_op.items():
        k = sum(1 for p in items if str(p["pred"]).strip() == str(p["gold"]).strip())
        lo_o, hi_o = wilson_ci(k, len(items))
        per_op[op] = {
            "n_total": len(items),
            "n_correct": k,
            "accuracy": k / len(items) if items else 0.0,
            "wilson_low": lo_o,
            "wilson_high": hi_o,
        }

    return {
        "n_total": n_total,
        "n_correct": n_correct,
        "accuracy": acc,
        "wilson_low": lo,
        "wilson_high": hi,
        "per_operator": per_op,
    }
