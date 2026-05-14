"""STaR (Self-Taught Reasoner) loop helper.

Pure-function over callables:
  generate_fn(prompt: str, k: int) -> list[str]    # K samples per prompt
  verifier_fn(prompt: str, candidate: str) -> bool # ground-truth check

For each row:
  1. Call generate_fn(prompt, k); keep all candidates that verifier_fn passes.
  2. If none pass AND rationalise=True, prepend a gold-answer hint to the
     prompt ("rationalise: <prompt> [gold=<answer>]") and try once more;
     accept the result as a 'rationalised positive'.

Returns a flat list of positive examples with the candidate, source row,
and a `rationalised: bool` flag. Used by axis B2 (STaR self-distill).
"""
from __future__ import annotations

from typing import Callable


def _rationalise_prompt(prompt: str, answer: str) -> str:
    return f"rationalise: {prompt} [gold={answer}]"


def run(
    rows: list[dict],
    generate_fn: Callable[[str, int], list[str]],
    verifier_fn: Callable[[str, str], bool],
    k: int = 8,
    rationalise: bool = False,
) -> list[dict]:
    positives: list[dict] = []
    for row in rows:
        prompt, answer = row["prompt"], row["answer"]
        cands = generate_fn(prompt, k)
        any_pass = False
        for c in cands:
            if verifier_fn(prompt, c):
                positives.append({
                    "id": row["id"],
                    "prompt": prompt,
                    "answer": answer,
                    "candidate": c,
                    "rationalised": False,
                })
                any_pass = True
        if not any_pass and rationalise:
            r_prompt = _rationalise_prompt(prompt, answer)
            r_cands = generate_fn(r_prompt, 1)
            for c in r_cands:
                if verifier_fn(r_prompt, c) or verifier_fn(prompt, c):
                    positives.append({
                        "id": row["id"],
                        "prompt": prompt,
                        "answer": answer,
                        "candidate": c,
                        "rationalised": True,
                    })
                    break
    return positives
