"""Pytest config — add cryptarithm_guess_plan to sys.path for `from cryptag import ...`."""
import sys
from pathlib import Path

_THIS = Path(__file__).resolve()
_ROOT = _THIS.parent.parent  # cryptarithm_guess_plan/
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
