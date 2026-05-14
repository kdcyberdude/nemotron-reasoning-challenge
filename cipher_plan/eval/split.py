# cipher_plan/eval/split.py
"""Deterministic id-hash held-out split for cipher problems.

Convention: an id whose last 2 hex chars are in [00..1f] is held out (~12.5% slice).
This is a pure function of the id; no randomness, fully reproducible.
"""
from __future__ import annotations


def is_held_out(problem_id: str) -> bool:
    """True iff the id's last 2 hex chars indicate held-out membership."""
    tail = problem_id.strip().lower()[-2:]
    try:
        return int(tail, 16) < 0x20
    except ValueError:
        return False


def partition_ids(ids: list[str]) -> tuple[list[str], list[str]]:
    """Return (held_out_ids, train_ids), preserving order."""
    held = [i for i in ids if is_held_out(i)]
    train = [i for i in ids if not is_held_out(i)]
    return held, train
