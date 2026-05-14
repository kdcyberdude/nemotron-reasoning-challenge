"""Substitution-cipher verifier.

A puzzle is a list of (ciphertext, plaintext) example pairs sharing a single
letter mapping (case-insensitive; non-letters pass through). The verifier
infers the mapping from the examples, applies it to the query, compares to
the candidate answer (lowercase, whitespace-normalised).
"""
from __future__ import annotations


def _normalise(s: str) -> str:
    return " ".join(s.lower().strip().split())


def _infer_map(examples: list[tuple[str, str]]) -> dict[str, str] | None:
    """Build a lower-case cipher->plain dict; return None if examples are inconsistent."""
    mapping: dict[str, str] = {}
    for ct, pt in examples:
        ct_lo, pt_lo = ct.lower(), pt.lower()
        if len(ct_lo) != len(pt_lo):
            return None
        for c, p in zip(ct_lo, pt_lo):
            if c.isalpha():
                if c in mapping and mapping[c] != p:
                    return None
                mapping[c] = p
            else:
                # Non-letter: must map to itself
                if c != p:
                    return None
    return mapping


def apply_map(examples: list[tuple[str, str]], query: str) -> str | None:
    """Decrypt `query` using a mapping inferred from `examples`. Returns None if inconsistent."""
    mapping = _infer_map(examples)
    if mapping is None:
        return None
    out_chars: list[str] = []
    for ch in query.lower():
        if ch.isalpha():
            if ch not in mapping:
                return None  # unknown letter — cannot decrypt
            out_chars.append(mapping[ch])
        else:
            out_chars.append(ch)
    return "".join(out_chars)


def verify(examples: list[tuple[str, str]], query: str, candidate: str) -> bool:
    decoded = apply_map(examples, query)
    if decoded is None:
        return False
    return _normalise(decoded) == _normalise(candidate)
