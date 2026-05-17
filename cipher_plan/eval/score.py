# cipher_plan/eval/score.py
"""Score model predictions against cipher ground truth.

Mirrors Kaggle's evaluation:
  1. Extract \boxed{...} content from prediction.
  2. Fall back to last quoted phrase if no \boxed{}.
  3. Exact string match (after .strip()).
  4. Report accuracy + Wilson 95% CI.
"""
from __future__ import annotations

import math
import re
from collections.abc import Iterable

QUOTED_RE = re.compile(r'"([^"]+)"')


def extract_boxed(text: str) -> str | None:
    """Extract the LAST \\boxed{...} content (Kaggle picks the last one).

    Handles answers that contain or start with '}' by taking the answer on the
    same line as the last \\boxed{ and stripping one trailing '}'.

    If no \\boxed{ found, fall back to the LAST quoted phrase. If neither, return None.
    """
    if text is None:
        return None
    needle = r"\boxed{"
    idx = text.rfind(needle)
    if idx != -1:
        line = text[idx + len(needle):].split('\n', 1)[0]
        close = line.rfind('}')
        return line[:close].strip() if close != -1 else line.strip()
    quoted = QUOTED_RE.findall(text)
    if quoted:
        return quoted[-1].strip()
    return None


def wilson_ci_lower(k: int, n: int, z: float = 1.96) -> float:
    """Wilson score interval lower bound for proportion k/n at confidence z (default 95%)."""
    if n == 0:
        return 0.0
    phat = k / n
    denom = 1 + z * z / n
    centre = phat + z * z / (2 * n)
    half = z * math.sqrt((phat * (1 - phat) / n) + z * z / (4 * n * n))
    return max(0.0, (centre - half) / denom)


def score_predictions(
    predictions: Iterable[dict],
    training_ids: set[str] | None = None,
) -> dict:
    """Score a list of {id, prediction, answer} dicts.

    Refuses (asserts) to score if any prediction id is in training_ids — this
    enforces the no-leakage discipline from the design spec.
    """
    predictions = list(predictions)
    if training_ids is not None:
        ids = {p["id"] for p in predictions}
        overlap = ids & training_ids
        assert not overlap, f"Eval/train overlap: {sorted(overlap)[:5]}..."
    n = len(predictions)
    correct: list[dict] = []
    incorrect: list[dict] = []
    for p in predictions:
        extracted = extract_boxed(p["prediction"]) or ""
        ok = extracted.strip() == p["answer"].strip()
        record = {"id": p["id"], "extracted": extracted, "answer": p["answer"], "ok": ok}
        (correct if ok else incorrect).append(record)
    n_correct = len(correct)
    accuracy = (n_correct / n) if n else 0.0
    return {
        "n": n,
        "n_correct": n_correct,
        "accuracy": accuracy,
        "wilson_lower": wilson_ci_lower(n_correct, n),
        "wilson_upper": 1.0 - wilson_ci_lower(n - n_correct, n),
        "incorrect_ids": [r["id"] for r in incorrect],
        "details": correct + incorrect,
    }
