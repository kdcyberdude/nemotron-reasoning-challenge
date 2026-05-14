"""RAFT (Rejection-sampling Fine-Tune) helper.

For each prompt, sample K candidates and keep only the FIRST one that the
verifier passes. Drops prompts where no sample passes. Used by axis B3.
"""
from __future__ import annotations

from typing import Callable


def run(
    rows: list[dict],
    generate_fn: Callable[[str, int], list[str]],
    verifier_fn: Callable[[str, str], bool],
    k: int = 8,
) -> list[dict]:
    out: list[dict] = []
    for row in rows:
        prompt, answer = row["prompt"], row["answer"]
        for c in generate_fn(prompt, k):
            if verifier_fn(prompt, c):
                out.append({"id": row["id"], "prompt": prompt, "answer": answer, "candidate": c})
                break
    return out
