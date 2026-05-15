"""Synthetic digit-equation puzzle generator (deduce + guess variants)."""
from __future__ import annotations

import hashlib
import random

from ..verifiers import eq_numeric as _vf
from ..verifiers.eq_numeric import _rule_vocabulary

# `=` is reserved by the verifier as the equation separator (it strips a
# trailing `= <answer>` off the query before parsing), so it cannot be used
# as an operator symbol without breaking round-trip parsing.
_OP_POOL = list("|/\\?@!#$%^&*+-")
_VOCAB = _rule_vocabulary()
_RULE_NAMES = list(_VOCAB.keys())


def _difficulty_to_params(d: int) -> tuple[int, int, int]:
    """Return (n_examples, n_distinct_ops, operand_max)."""
    table = {1: (3, 1, 9), 2: (4, 1, 99), 3: (4, 2, 99), 4: (5, 2, 999), 5: (6, 3, 999)}
    return table.get(max(1, min(5, d)), (4, 2, 99))


def generate_one(seed: int, difficulty: int, variant: str = "deduce") -> dict:
    assert variant in ("deduce", "guess")
    n_ex, n_ops, op_max = _difficulty_to_params(difficulty)
    op_max = max(10, op_max)

    # Outer retry loop: regenerate with a perturbed seed if the verifier
    # cannot reproduce the answer (e.g., underdetermined rule from a single
    # example). Deterministic: same seed -> same sequence of attempts.
    for _outer in range(10):
        # Combine seed + retry counter into a stable int for random.Random
        rng_seed = int(hashlib.md5(f"{seed}:{_outer}".encode()).hexdigest(), 16)
        rng = random.Random(rng_seed)

        # Pick distinct operator symbols and assign each a rule
        ops = rng.sample(_OP_POOL, n_ops)
        op_rules = {op: rng.choice(_RULE_NAMES) for op in ops}
        examples: list[tuple[str, str]] = []
        for _ in range(n_ex):
            op = rng.choice(ops)
            rule = _VOCAB[op_rules[op]]
            # Try to find inputs whose result is sensible (not negative-only or absurd)
            for _attempt in range(20):
                a, b = rng.randint(1, op_max), rng.randint(1, op_max)
                try:
                    r = rule(a, b)
                    if r is None:
                        continue
                    examples.append((f"{a}{op}{b}", str(r)))
                    break
                except Exception:
                    continue

        # Build query: deduce uses one of the seen operators; guess uses an unseen one
        if variant == "deduce":
            q_op = rng.choice(ops)
        else:
            unseen = [c for c in _OP_POOL if c not in ops]
            q_op = rng.choice(unseen)

        qa, qb = rng.randint(1, op_max), rng.randint(1, op_max)
        query_str = f"{qa}{q_op}{qb}"

        # Use the verifier itself to compute the answer so round-trip is
        # guaranteed by construction. The verifier may pick a different rule
        # than the generator chose (when the operator's examples are
        # underdetermined), but its output is the canonical answer for the
        # examples + query as presented.
        answer = _vf.apply(examples, query_str)
        if answer is None:
            continue  # retry with perturbed rng
        break
    else:
        raise RuntimeError(f"could not synthesise a verifiable puzzle (seed={seed}, d={difficulty})")

    body = "\n".join(f"{lhs} = {rhs}" for lhs, rhs in examples)
    prompt = (
        "In Alice's Wonderland, a secret set of transformation rules is applied to "
        "equations. Below are a few examples:\n"
        f"{body}\n"
        f"Now, determine the result for: {query_str}"
    )
    cat = f"equation_numeric_{variant}"
    pid = hashlib.md5(f"{cat}:{seed}:{difficulty}".encode()).hexdigest()[:8]
    return {
        "id": pid,
        "category": cat,
        "prompt": prompt,
        "answer": answer,
        "examples": examples,
        "query": query_str,
    }


def generate_batch(n: int, seed: int, variant: str = "deduce", difficulty_bins: tuple[int, ...] = (1, 2, 3)) -> list[dict]:
    rng = random.Random(seed)
    rows: list[dict] = []
    for _ in range(n):
        d = rng.choice(difficulty_bins)
        s = rng.randint(0, 2**31 - 1)
        rows.append(generate_one(seed=s, difficulty=d, variant=variant))
    return rows
