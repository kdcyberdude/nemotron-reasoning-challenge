"""Synthetic cipher puzzle generator.

Each puzzle: random monoalphabetic substitution applied to a small word bank.
Difficulty parameter scales (n_examples, query_length, vocab_size).
Output schema mirrors train.csv (id, prompt, answer) plus extra fields
(category, examples, query) for verifier round-tripping.
"""
from __future__ import annotations

import hashlib
import random
import string

WORD_BANK = [
    "queen", "discovers", "near", "valley", "dragon", "dreams", "inside", "castle",
    "student", "creates", "the", "magical", "door", "golden", "follows", "princess",
    "reads", "mysterious", "secret", "cat", "imagines", "book", "river", "sings",
    "alice", "wonders", "through", "garden", "rabbit", "vanishes", "into", "mirror",
    "knight", "guards", "ancient", "sword", "wizard", "studies", "old", "spell",
]


def _build_substitution(rng: random.Random) -> dict[str, str]:
    perm = list(string.ascii_lowercase)
    rng.shuffle(perm)
    return dict(zip(string.ascii_lowercase, perm))


def _encrypt(text: str, sub: dict[str, str]) -> str:
    out = []
    for ch in text.lower():
        if ch.isalpha():
            out.append(sub[ch])
        else:
            out.append(ch)
    return "".join(out)


def _difficulty_to_params(d: int) -> tuple[int, int, int]:
    """Return (n_examples, words_per_example, query_length)."""
    table = {
        1: (4, 3, 3),
        2: (5, 4, 4),
        3: (5, 5, 5),
        4: (6, 6, 5),
        5: (7, 7, 6),
    }
    return table.get(max(1, min(5, d)), (5, 4, 4))


def generate_one(seed: int, difficulty: int) -> dict:
    rng = random.Random(seed)
    sub = _build_substitution(rng)
    n_ex, w_per, q_len = _difficulty_to_params(difficulty)
    examples_pairs: list[tuple[str, str]] = []
    used_sents: set[str] = set()
    used_words: list[str] = []
    while len(examples_pairs) < n_ex:
        words = [rng.choice(WORD_BANK) for _ in range(w_per)]
        sent = " ".join(words)
        if sent in used_sents:
            continue
        used_sents.add(sent)
        used_words.extend(words)
        examples_pairs.append((_encrypt(sent, sub), sent))
    # Restrict query to words seen in examples so every query letter is
    # covered by the inferred mapping (verifier requirement).
    query_words = [rng.choice(used_words) for _ in range(q_len)]
    query_plain = " ".join(query_words)
    query_cipher = _encrypt(query_plain, sub)
    body = "\n".join(f"{ct} -> {pt}" for ct, pt in examples_pairs)
    prompt = (
        "In Alice's Wonderland, secret encryption rules are used on text. "
        "Here are some examples:\n"
        f"{body}\n"
        f"Now, decrypt the following text: {query_cipher}"
    )
    pid = hashlib.md5(f"cipher:{seed}:{difficulty}".encode()).hexdigest()[:8]
    return {
        "id": pid,
        "category": "cipher",
        "prompt": prompt,
        "answer": query_plain,
        "examples": examples_pairs,
        "query": query_cipher,
    }


def generate_batch(n: int, seed: int, difficulty_bins: tuple[int, ...] = (1, 2, 3, 4, 5)) -> list[dict]:
    rng = random.Random(seed)
    rows: list[dict] = []
    for i in range(n):
        d = rng.choice(difficulty_bins)
        s = rng.randint(0, 2**31 - 1)
        rows.append(generate_one(seed=s, difficulty=d))
    return rows
