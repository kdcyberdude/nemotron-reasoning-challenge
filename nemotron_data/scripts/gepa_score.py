"""Shared scoring helpers for GEPA scripts (category-agnostic).

Copied from ``all_hard_categories_plan/ahc/score.py`` so GEPA runners do not depend on
category-specific solvers and can be reused for other problem types later.
"""
from __future__ import annotations

import math
from typing import Any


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
    line = text[idx + len(needle) :].split("\n", 1)[0]
    close = line.rfind("}")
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
    """Numeric equality with tolerance if BOTH parse as floats; else string equality."""
    if candidate is None or gold is None:
        return False
    cf, gf = _try_float(candidate), _try_float(gold)
    if cf is not None and gf is not None:
        return math.isclose(cf, gf, abs_tol=tol, rel_tol=tol)
    return _normalise_string(candidate) == _normalise_string(gold)


def prediction_text(
    prediction: Any,
    *,
    output_fields: tuple[str, ...] = ("reasoning", "answer"),
) -> str:
    parts: list[str] = []
    for field in output_fields:
        val = getattr(prediction, field, None)
        if val:
            parts.append(str(val))
    return "\n".join(parts) if parts else str(prediction)


def extract_prediction_answer(
    prediction: Any,
    *,
    answer_field: str = "answer",
    output_fields: tuple[str, ...] = ("reasoning", "answer"),
) -> str | None:
    """Extract the model answer from a DSPy prediction using generic \\boxed{} parsing.

    1. Prefer ``answer_field``: last \\boxed{...} inside it, else stripped raw text.
    2. Else last \\boxed{...} over all ``output_fields`` concatenated (reasoning + answer).
    """
    raw_answer = str(getattr(prediction, answer_field, "") or "")
    if raw_answer:
        boxed = extract_boxed(raw_answer)
        if boxed is not None:
            return boxed
        stripped = raw_answer.strip()
        if stripped:
            return stripped

    text = prediction_text(prediction, output_fields=output_fields)
    boxed = extract_boxed(text)
    return boxed if boxed is not None else None
