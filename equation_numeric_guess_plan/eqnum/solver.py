"""Fit candidate operator families against a set of example equations.

Given example (a, b, rhs) tuples from one puzzle, enumerate the family
catalog from `grammar.FAMILIES` and return those families whose deterministic
`apply` matches all examples.

Used for:
- Per-puzzle "ambiguity" detection (multiple families fit → ambiguous puzzle).
- "Unsolvable" detection (zero families fit → real puzzle uses a rule
  not in our gym; flag for teacher distillation).
- Synthetic dataset filtering (reject puzzles where unique-fit fails).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .grammar import FAMILIES
from .verifier import is_correct


@dataclass
class SolveResult:
    unique: bool
    consistent_families: list[str]
    signature: str = ""   # '|'-joined sorted family names for stable grouping


def fit_operators(
    examples: Iterable[tuple[str, str, str]],
    candidates: Iterable[str] | None = None,
) -> SolveResult:
    """Return families consistent with every (a, b, rhs) tuple."""
    examples = list(examples)
    pool = list(candidates) if candidates is not None else list(FAMILIES.keys())
    consistent: list[str] = []
    for fam in pool:
        family = FAMILIES.get(fam)
        if family is None:
            continue
        ok = True
        for a, b, rhs in examples:
            try:
                pred = family.apply(a, b)
            except (ValueError, ZeroDivisionError, TypeError):
                ok = False
                break
            if pred is None:
                ok = False
                break
            if not is_correct(pred, rhs):
                ok = False
                break
        if ok:
            consistent.append(fam)
    signature = "|".join(sorted(consistent))
    return SolveResult(unique=(len(consistent) == 1), consistent_families=consistent, signature=signature)
