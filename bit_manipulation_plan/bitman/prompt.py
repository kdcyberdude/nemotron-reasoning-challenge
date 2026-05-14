"""Parse bit_manipulation puzzle prompts into (demos, query_input)."""
from __future__ import annotations

from typing import List, Tuple

from bit_manipulation_plan.bitman.verifier import parse_binary


def parse_demos_and_query(prompt: str) -> Tuple[List[Tuple[int, int]], int]:
    """Extract demo (input, output) pairs and the query input from a prompt.

    Tolerates leading/trailing whitespace and the canonical Wonderland prompt
    format used in train.csv / failed_predictions.jsonl.
    """
    demos: List[Tuple[int, int]] = []
    query: int | None = None
    for raw in (prompt or "").splitlines():
        ln = raw.strip()
        if " -> " in ln and len(ln) <= 30:
            a, b = ln.split(" -> ")
            try:
                demos.append((parse_binary(a), parse_binary(b)))
            except AssertionError:
                continue
        elif ln.startswith("Now, determine the output for:"):
            q_str = ln.split(":", 1)[1].strip()
            try:
                query = parse_binary(q_str)
            except AssertionError:
                continue
    if query is None:
        raise ValueError("no query input found in prompt")
    return demos, query
