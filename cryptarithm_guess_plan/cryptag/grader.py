"""Thin re-export of the Kaggle-aligned grader from cryptarithm_plan.

We don't fork because the grader is the single source of truth for Kaggle
scoring behavior; both workstreams must agree. cryptarithm_plan/ has no
package __init__.py, so we add its path to sys.path and import the inner
module directly.
"""
from __future__ import annotations
import sys
from pathlib import Path

_CRYPTA_ROOT = Path(__file__).resolve().parent.parent.parent / "cryptarithm_plan"
if str(_CRYPTA_ROOT) not in sys.path:
    sys.path.insert(0, str(_CRYPTA_ROOT))

from crypta.grader import extract_answer, verify  # type: ignore[import-not-found]  # noqa: F401, E402

__all__ = ["extract_answer", "verify"]
