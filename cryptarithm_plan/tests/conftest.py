"""Pytest configuration: add cryptarithm_plan/ to sys.path so tests can
`from crypta.X import Y` without installing the package.
"""
import sys
from pathlib import Path

_PLAN_ROOT = Path(__file__).resolve().parent.parent  # cryptarithm_plan/
if str(_PLAN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLAN_ROOT))
