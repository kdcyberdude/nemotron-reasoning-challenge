"""Synthetic symbolic-equation puzzle generator (deduce + guess variants).

Sample symbol<->digit bijection, rule per operator from the eq_numeric
vocabulary, example operand-strings; encode result via inverse bijection.
"""
from __future__ import annotations

import hashlib
import random

from ..verifiers.eq_numeric import _rule_vocabulary

_OP_POOL = list("|/\\?@!#$%^&*+-=")
# Lowercase letters: never collide with verifier _OP_CHARS, never collide with digits.
# Provides 26 safe symbols, well above the max difficulty (n_sym=8).
_SYM_POOL = list("abcdefghijklmnopqrstuvwxyz")
_VOCAB = _rule_vocabulary()
_RULE_NAMES = list(_VOCAB.keys())


def _difficulty_to_params(d: int) -> tuple[int, int, int, int]:
    """Return (n_examples, n_symbols, n_ops, max_digit_len)."""
    table = {
        1: (3, 4, 1, 2),
        2: (4, 5, 1, 2),
        3: (4, 6, 2, 3),
        4: (5, 7, 2, 3),
        5: (6, 8, 3, 3),
    }
    return table.get(max(1, min(5, d)), (4, 5, 1, 2))


def _encode(n: int, inv: dict[int, str]) -> str | None:
    try:
        return "".join(inv[int(d)] for d in str(abs(n)))
    except KeyError:
        return None


def generate_one(seed: int, difficulty: int, variant: str = "deduce") -> dict:
    assert variant in ("deduce", "guess")
    rng = random.Random(seed)
    n_ex, n_sym, n_ops, max_dl = _difficulty_to_params(difficulty)
    syms = rng.sample(_SYM_POOL, n_sym)
    digits = list(range(10))
    rng.shuffle(digits)
    digit_assign = digits[:n_sym]
    mapping = dict(zip(syms, digit_assign))
    inv = {v: k for k, v in mapping.items()}

    ops = rng.sample(_OP_POOL, n_ops)
    op_rules = {op: rng.choice(_RULE_NAMES) for op in ops}

    examples: list[tuple[str, str]] = []
    for _ in range(n_ex):
        op = rng.choice(ops)
        rule = _VOCAB[op_rules[op]]
        for _attempt in range(40):
            la = rng.randint(1, max_dl)
            lb = rng.randint(1, max_dl)
            a_sym = "".join(rng.choice(syms) for _ in range(la))
            b_sym = "".join(rng.choice(syms) for _ in range(lb))
            try:
                a = int("".join(str(mapping[c]) for c in a_sym))
                b = int("".join(str(mapping[c]) for c in b_sym))
                r = rule(a, b)
                r_sym = _encode(r, inv)
                if r_sym is None:
                    continue
                examples.append((f"{a_sym}{op}{b_sym}", r_sym))
                break
            except Exception:
                continue

    if variant == "deduce":
        q_op = rng.choice(ops)
        q_rule = _VOCAB[op_rules[q_op]]
    else:
        unseen = [c for c in _OP_POOL if c not in ops]
        q_op = rng.choice(unseen)
        q_rule = _VOCAB["absdiff"]

    qr_sym = None
    for _attempt in range(400):
        la = rng.randint(1, max_dl)
        lb = rng.randint(1, max_dl)
        qa_sym = "".join(rng.choice(syms) for _ in range(la))
        qb_sym = "".join(rng.choice(syms) for _ in range(lb))
        try:
            qa = int("".join(str(mapping[c]) for c in qa_sym))
            qb = int("".join(str(mapping[c]) for c in qb_sym))
            qr = q_rule(qa, qb)
            qr_sym = _encode(qr, inv)
            if qr_sym is not None:
                break
        except Exception:
            continue
    if qr_sym is None:
        raise RuntimeError("could not synthesise a query for this seed")

    query_str = f"{qa_sym}{q_op}{qb_sym}"
    body = "\n".join(f"{lhs} = {rhs}" for lhs, rhs in examples)
    prompt = (
        "In Alice's Wonderland, a secret set of transformation rules is applied to "
        "equations. Below are a few examples:\n"
        f"{body}\n"
        f"Now, determine the result for: {query_str}"
    )
    cat = f"cryptarithm_{variant}"
    pid = hashlib.md5(f"{cat}:{seed}:{difficulty}".encode()).hexdigest()[:8]
    return {
        "id": pid,
        "category": cat,
        "prompt": prompt,
        "answer": qr_sym,
        "examples": examples,
        "query": query_str,
    }


def generate_batch(n: int, seed: int, variant: str = "deduce", difficulty_bins: tuple[int, ...] = (1, 2, 3)) -> list[dict]:
    rng = random.Random(seed)
    rows: list[dict] = []
    while len(rows) < n:
        d = rng.choice(difficulty_bins)
        s = rng.randint(0, 2**31 - 1)
        try:
            rows.append(generate_one(seed=s, difficulty=d, variant=variant))
        except RuntimeError:
            continue
    return rows
