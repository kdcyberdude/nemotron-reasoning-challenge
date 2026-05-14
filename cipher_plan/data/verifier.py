# cipher_plan/data/verifier.py
"""Substitution-cipher verifier.

σ is a dict mapping lowercase letter -> lowercase letter (a bijection on a-z).
apply_substitution(text, σ) maps each letter of text through σ; spaces and
non-letter chars pass through unchanged.

verify(ciphertext, σ, expected_plain) returns True iff applying σ⁻¹ to the
ciphertext yields expected_plain — i.e., the cipher decrypts correctly.
"""
from __future__ import annotations

import random
import string

ALPHA = string.ascii_lowercase


def build_substitution(seed: int) -> dict[str, str]:
    """Sample a uniformly random bijection σ: a-z → a-z."""
    rng = random.Random(seed)
    letters = list(ALPHA)
    shuffled = letters[:]
    rng.shuffle(shuffled)
    return dict(zip(letters, shuffled))


def apply_substitution(text: str, sigma: dict[str, str]) -> str:
    """Apply σ letter-by-letter to text. Non-letter chars pass through."""
    return "".join(sigma.get(c, c) for c in text)


def invert(sigma: dict[str, str]) -> dict[str, str]:
    """Return σ⁻¹."""
    return {v: k for k, v in sigma.items()}


def verify(ciphertext: str, sigma: dict[str, str], expected_plain: str) -> bool:
    """Return True iff encrypting expected_plain with σ yields ciphertext.

    Equivalently: decrypts ciphertext with σ⁻¹ and compares to expected_plain
    (for bijective σ both formulations are identical; this form is always
    well-defined even when σ is not a bijection).
    """
    return apply_substitution(expected_plain, sigma) == ciphertext
