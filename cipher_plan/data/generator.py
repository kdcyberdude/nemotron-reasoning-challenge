# cipher_plan/data/generator.py
"""Generate substitution-cipher problems in the train.csv prompt format.

A generated problem is dict with keys:
  - "prompt": exact-format prompt string (matching real train.csv cipher problems)
  - "answer": ground-truth plaintext of the query
  - "sigma":  bijection σ used (dict letter→letter)
  - "demos":  list of (ciphertext, plaintext) pairs used in the prompt
"""
from __future__ import annotations

import random

from .verifier import apply_substitution, build_substitution

PROMPT_HEADER = "In Alice's Wonderland, secret encryption rules are used on text. Here are some examples:"
PROMPT_QUERY = "Now, decrypt the following text:"


def generate_problem(
    *,
    seed: int,
    n_demos: int,
    query_words: int,
    vocab: list[str],
) -> dict:
    """Generate a single cipher problem with a Wonderland-style prompt."""
    rng = random.Random(seed)
    sigma = build_substitution(seed=seed + 7919)  # decoupled stream from word sampling

    def sample_phrase(n_words: int) -> str:
        return " ".join(rng.choice(vocab) for _ in range(n_words))

    # Sample n_demos demos with 3–5 plaintext words each
    demos: list[tuple[str, str]] = []
    for _ in range(n_demos):
        words = rng.randint(3, 5)
        plain = sample_phrase(words)
        cipher = apply_substitution(plain, sigma)
        demos.append((cipher, plain))

    # Sample the query plaintext, then encrypt it
    query_plain = sample_phrase(query_words)
    query_cipher = apply_substitution(query_plain, sigma)

    demo_lines = "\n".join(f"{c} -> {p}" for c, p in demos)
    prompt = f"{PROMPT_HEADER}\n{demo_lines}\n{PROMPT_QUERY} {query_cipher}"

    return {
        "prompt": prompt,
        "answer": query_plain,
        "sigma": sigma,
        "demos": demos,
    }
