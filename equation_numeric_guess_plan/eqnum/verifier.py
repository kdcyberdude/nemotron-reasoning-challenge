"""Programmatic answer checker for equation_numeric_* puzzles.

train.csv answers preserve their literal form: 51 / 732 answers have meaningful
leading zeros (e.g. "0271" is distinct from "271"), and some answers carry
operator-symbol markers ("17/", "*53"). The verifier therefore does **exact
string match after whitespace strip** — it does NOT normalise leading zeros.
"""
from __future__ import annotations


def normalize(s: object) -> str:
    """Strip whitespace and stringify. No numeric normalisation."""
    return str(s).strip()


def is_correct(predicted: object, gold: object) -> bool:
    if predicted is None or gold is None:
        return False
    return normalize(predicted) == normalize(gold)
