"""Pytest configuration: add equation_numeric_guess_plan/ to sys.path so tests can
`from eqnum.X import Y` without installing the package.
"""
import sys
from pathlib import Path

_PLAN_ROOT = Path(__file__).resolve().parent.parent  # equation_numeric_guess_plan/
if str(_PLAN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLAN_ROOT))
