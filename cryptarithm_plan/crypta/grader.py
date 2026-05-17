"""Kaggle-aligned answer extraction + verification.

Logic mirrors nemotron_inference_home.py:148-183 so local grading
behaves identically to the leaderboard scorer:
  1. Prefer content inside \\boxed{...}
  2. Fall back to "Final answer:" / "Answer:" patterns
  3. Fall back to last numeric value in the text
Verification: numeric tolerance (rel 1e-2, abs 1e-5) OR lowercase string equality.

Intentional deviations from reference:
  - _looks_numeric rejects zero-padded integers (e.g., "01010001") so they fall
    through to string equality instead of erroneously passing via numeric tolerance.
  - Added "Answer:\\s*([^\\n]+)" fallback pattern; reference omits this.
"""
from __future__ import annotations
import math
import re


_FALLBACK_PATTERNS = [
    re.compile(r"Final answer is:\s*([^\n]+)"),
    re.compile(r"Final answer\s*[:：]\s*([^\n]+)"),
    re.compile(r"final answer\s*[:：]\s*([^\n]+)", re.IGNORECASE),
    re.compile(r"Answer\s*[:：]\s*([^\n]+)"),
]
_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


def extract_answer(text: str) -> str:
    """Extract a single-string answer matching Kaggle's prioritization."""
    if not text:
        return "NOT_FOUND"

    # 1. \boxed{} wins — find the LAST \boxed{ and take to the last '}' on
    # that line. Handles '}'-prefixed answers AND post-closing content.
    needle = r"\boxed{"
    idx = text.rfind(needle)
    if idx != -1:
        line = text[idx + len(needle):].split('\n', 1)[0]
        close = line.rfind('}')
        return line[:close].strip() if close != -1 else line.strip()

    # 2. Final-answer patterns
    for pat in _FALLBACK_PATTERNS:
        matches = pat.findall(text)
        if matches:
            return matches[-1].strip()

    # 3. Last numeric value anywhere
    numbers = _NUMBER_RE.findall(text)
    if numbers:
        return numbers[-1]

    # 4. Last non-empty line as last resort
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1] if lines else "NOT_FOUND"


_NUMERIC_RE = re.compile(r"^-?\d+(?:\.\d+)?$")


def _looks_numeric(s: str) -> bool:
    """True only when s is a bare number with no leading zeros (except '0' itself)."""
    if not _NUMERIC_RE.match(s):
        return False
    # Reject zero-padded integers like "01010001" — treat as strings
    stripped = s.lstrip("-")
    if len(stripped) > 1 and stripped.startswith("0") and "." not in stripped:
        return False
    return True


def verify(gold: str, predicted: str) -> bool:
    """Compare gold to predicted: numeric tolerance OR case-insensitive string match."""
    gold = (gold or "").strip()
    predicted = (predicted or "").strip()
    if _looks_numeric(gold) and _looks_numeric(predicted):
        try:
            return math.isclose(
                float(gold),
                float(predicted),
                rel_tol=1e-2,  # Kaggle-grader-aligned relative tolerance
                abs_tol=1e-5,  # Kaggle-grader-aligned absolute tolerance
            )
        except (ValueError, TypeError):
            pass
    return predicted.lower() == gold.lower()
