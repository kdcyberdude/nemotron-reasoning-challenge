"""Synthetic 8-bit transform puzzle generator.

Sample a program (1..3 ops drawn from verifiers.bit_manip._OPS), pick N example
bytes, apply the program to each, format as a bit_manipulation prompt.
Difficulty 1 = depth-1 program, 5 examples; difficulty 5 = depth-3, 8 examples.
"""
from __future__ import annotations

import hashlib
import random

from ..verifiers.bit_manip import _OPS, _apply_program, _to_bin8


def _difficulty_to_params(d: int) -> tuple[int, int]:
    """Return (program_depth, n_examples)."""
    table = {1: (1, 5), 2: (1, 6), 3: (2, 7), 4: (2, 8), 5: (3, 8)}
    return table.get(max(1, min(5, d)), (2, 7))


def generate_one(seed: int, difficulty: int) -> dict:
    rng = random.Random(seed)
    depth, n_ex = _difficulty_to_params(difficulty)
    prog = tuple(rng.choice(_OPS) for _ in range(depth))
    inputs: list[int] = []
    while len(inputs) < n_ex:
        x = rng.randint(0, 255)
        if x not in inputs:
            inputs.append(x)
    pairs = [(_to_bin8(x), _to_bin8(_apply_program(prog, x))) for x in inputs]
    while True:
        q = rng.randint(0, 255)
        if q not in inputs:
            break
    query_bin = _to_bin8(q)
    answer_bin = _to_bin8(_apply_program(prog, q))
    body = "\n".join(f"{a} -> {b}" for a, b in pairs)
    prompt = (
        "In Alice's Wonderland, a secret bit manipulation rule transforms 8-bit "
        "binary numbers. The transformation involves operations like bit shifts, "
        "rotations, XOR, AND, OR, NOT, and possibly majority or choice functions.\n\n"
        "Here are some examples of input -> output:\n"
        f"{body}\n"
        f"Now, determine the output for: {query_bin}"
    )
    pid = hashlib.md5(f"bit_manip:{seed}:{difficulty}".encode()).hexdigest()[:8]
    return {
        "id": pid,
        "category": "bit_manipulation",
        "prompt": prompt,
        "answer": answer_bin,
        "examples": pairs,
        "query": query_bin,
    }


def generate_batch(n: int, seed: int, difficulty_bins: tuple[int, ...] = (1, 2, 3, 4, 5)) -> list[dict]:
    rng = random.Random(seed)
    rows: list[dict] = []
    for _ in range(n):
        d = rng.choice(difficulty_bins)
        s = rng.randint(0, 2**31 - 1)
        rows.append(generate_one(seed=s, difficulty=d))
    return rows
