"""Synthetic cryptarithm puzzle generator.

Sample an operator from the grammar weighted by quota, sample a
symbol↔digit bijection, sample example operands, compute the gold
answer via the operator, re-verify uniqueness with the solver, emit
the puzzle in the same prompt format as train.csv.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from .grammar import GRAMMAR, lookup, operator_names
from .solver import solve, Outcome


# Exclude comma (used as operand separator for binary operators) and whitespace.
# Also exclude backslash and quote chars that can break JSON serialization.
_SYMBOL_POOL = list("!@#$%^&*()[]{}<>/?+~`-_=|;:.")


def _build_prompt(examples: list[tuple[str, str]], query_lhs: str) -> str:
    body = "\n".join(f"{lhs} = {rhs}" for lhs, rhs in examples)
    return (
        "In Alice's Wonderland, a secret set of transformation rules is applied to equations. "
        "Below are a few examples:\n"
        f"{body}\n"
        f"Now, determine the result for: {query_lhs}"
    )


@dataclass
class GenerateConfig:
    n: int
    seed: int
    out_path: Path
    operator_quota: dict[str, float] = field(default_factory=lambda: {n: 1.0 for n in operator_names()})
    n_examples_min: int = 4
    n_examples_max: int = 6
    operand_min: int = 10
    operand_max: int = 999
    n_symbols_min: int = 4
    n_symbols_max: int = 8


def _weighted_choice(rng: random.Random, weights: dict[str, float]) -> str:
    keys = list(weights.keys())
    total = sum(weights.values())
    r = rng.uniform(0, total)
    cum = 0.0
    for k in keys:
        cum += weights[k]
        if r <= cum:
            return k
    return keys[-1]


def _sample_one(rng: random.Random, cfg: GenerateConfig) -> dict | None:
    op_name = _weighted_choice(rng, cfg.operator_quota)
    op = lookup(op_name)

    # Generate puzzles in Template A (operator-inference) format:
    #   LHS = "{a}{sep}{b}" where a, b are plain integers and sep is a fixed
    #   non-digit symbol, RHS = plain integer result.
    # This format lets the solver work through operator-inference mode, which
    # is fast and handles all operators including concat.
    # The secret is: examples use DIFFERENT separators each attempt, so the
    # "Alice's Wonderland" framing is "the symbol encodes the operation."
    # For unary operators (arity=1) we use a single operand with no separator.
    op_sep = rng.choice(_SYMBOL_POOL)  # the "secret operator" symbol

    def _make_operand(width: int) -> int:
        first = rng.randint(1, 9)  # no leading zeros
        rest = [rng.randint(0, 9) for _ in range(width - 1)]
        return int("".join(str(d) for d in [first] + rest))

    operand_width = rng.randint(2, 3)

    n_examples = rng.randint(cfg.n_examples_min, cfg.n_examples_max)
    examples: list[tuple[str, str]] = []
    for _ in range(n_examples):
        operands_int: list[int] = []
        for _ in range(op.arity):
            operands_int.append(_make_operand(operand_width))
        try:
            result = op.compute(operands_int)
        except (ValueError, ZeroDivisionError):
            return None
        # RHS must be a non-negative integer for Template A
        if result < 0:
            return None
        lhs = op_sep.join(str(o) for o in operands_int)
        examples.append((lhs, str(result)))

    # Query
    operands_int = []
    for _ in range(op.arity):
        operands_int.append(_make_operand(operand_width))
    try:
        gold = op.compute(operands_int)
    except (ValueError, ZeroDivisionError):
        return None
    if gold < 0:
        return None
    query_lhs = op_sep.join(str(o) for o in operands_int)

    # Verify uniqueness via solver (Template A mode; operand_separator=None so
    # the solver auto-detects the separator from the LHS digits+symbol pattern).
    res = solve(examples, query_lhs, operand_separator=None, time_limit_ms=3000)
    if res.outcome != Outcome.UNIQUE or res.answer != str(gold):
        return None

    # Answer is the gold numeric string (matches Template A RHS format)
    encoded_gold = str(gold)

    prompt = _build_prompt(examples, query_lhs)
    pid = "synth_" + hashlib.sha256(prompt.encode()).hexdigest()[:10]
    return {
        "id": pid,
        "prompt": prompt,
        "answer": encoded_gold,
        "rule_signature": op_name,
        "subtype": "deduce",
    }


def generate(cfg: GenerateConfig) -> int:
    rng = random.Random(cfg.seed)
    cfg.out_path.parent.mkdir(parents=True, exist_ok=True)
    n_written = 0
    n_attempts = 0
    max_attempts = cfg.n * 20  # cap retry budget
    with cfg.out_path.open("w") as f:
        while n_written < cfg.n and n_attempts < max_attempts:
            n_attempts += 1
            row = _sample_one(rng, cfg)
            if row is None:
                continue
            f.write(json.dumps(row) + "\n")
            n_written += 1
    return n_written


def _cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=Path("dataset/synth_v1.jsonl"))
    ap.add_argument("--operator-quota", type=str, default=None, help='JSON dict of {op_name: weight}')
    args = ap.parse_args()
    quota = json.loads(args.operator_quota) if args.operator_quota else {n: 1.0 for n in operator_names()}
    cfg = GenerateConfig(n=args.n, seed=args.seed, out_path=args.out, operator_quota=quota)
    n = generate(cfg)
    print(f"Wrote {n} puzzles to {args.out}")


if __name__ == "__main__":
    _cli()
