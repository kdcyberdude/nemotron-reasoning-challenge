"""bit_manipulation eval — \\boxed{} extraction + Wilson CI scorer."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import List, Optional


_BOXED_RE = re.compile(r"\\boxed\{\s*([01]{8})\s*\}")
_BOXED_LAST_RE = re.compile(r"\\boxed\{\s*([01]{8})\s*\}(?!.*\\boxed)", re.DOTALL)


def extract_boxed_answer(text: str) -> Optional[str]:
    """Extract the LAST \\boxed{8-bit-binary} in the text.

    If the model writes multiple \\boxed{} (intermediate thoughts), only the
    final one counts as its answer.
    """
    if not text:
        return None
    matches = _BOXED_RE.findall(text)
    if not matches:
        return None
    return matches[-1]


@dataclass
class Prediction:
    id: str
    answer: str           # ground truth 8-bit binary
    prediction: str       # model's extracted answer (or "" if none)


def _wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, centre - half), min(1.0, centre + half)


def score_predictions(preds: List[Prediction]) -> dict:
    n_total = len(preds)
    n_correct = sum(1 for p in preds if p.prediction == p.answer)
    acc = n_correct / n_total if n_total else 0.0
    lo, hi = _wilson_ci(n_correct, n_total)
    return {
        "n_total": n_total,
        "n_correct": n_correct,
        "accuracy": acc,
        "wilson_lower": lo,
        "wilson_upper": hi,
    }
