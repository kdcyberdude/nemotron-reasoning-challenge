"""Hash-based split assignment for bit_manipulation puzzles."""
from __future__ import annotations

import hashlib

HELD_OUT_BUCKETS = 12  # ~12% → ~190-200 problems on a 1,602-row corpus

BIT_MANIPULATION_PROMPT_MARKER = "secret bit manipulation rule transforms 8-bit binary numbers"


def id_hash_bucket(problem_id: str) -> int:
    h = hashlib.sha256(problem_id.encode("utf-8")).hexdigest()
    return int(h[:8], 16) % 100


def classify_id(problem_id: str) -> str:
    return "held_out" if id_hash_bucket(problem_id) < HELD_OUT_BUCKETS else "train_pool"


def is_bit_manipulation(prompt: str) -> bool:
    return BIT_MANIPULATION_PROMPT_MARKER in (prompt or "")
