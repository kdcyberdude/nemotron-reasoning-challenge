"""Reproducible synthetic generator for equation_numeric puzzles.

Generates puzzles in the same surface form as train.csv:
- Wonderland frame header.
- k example equations `A<op>B = RHS`.
- Probe line `Now, determine the result for: A<op>B`.

Modes:
- "deduce": probe operator appears in at least one example.
- "guess": probe operator never appears in the example block.

Multi-operator mode (multi_op=True, default):
  92% of real puzzles show multiple different operator symbols in the example
  block. When multi_op=True, deduce puzzles include 1-2 probe-operator examples
  mixed with distractor examples that use other symbols and random families.
  This matches the real distribution and forces the model to identify which
  examples are relevant to the probe operator before deriving its rule.

The operator-family inventory comes from `grammar.gym_families()`.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Iterable

from .grammar import FAMILIES, gym_families

_FRAME = (
    "In Alice's Wonderland, a secret set of transformation rules is applied "
    "to equations. Below are a few examples:\n"
)
_DEFAULT_SYMBOLS = ["+", "-", "*", "/", "{", "}", "|", "\\", "?", "@", "!", "$", "%", "^", "&", "#"]


def _z2(n: int) -> str:
    return f"{n:02d}"


def _sample_operand(rng: random.Random) -> str:
    return _z2(rng.randint(0, 99))


def _sample_example(rng: random.Random, symbol: str, family: str) -> dict | None:
    """Sample one example. Returns None if the family is undefined on these operands."""
    a, b = _sample_operand(rng), _sample_operand(rng)
    rhs = FAMILIES[family].apply(a, b)
    if rhs is None:
        return None
    return {"lhs": f"{a}{symbol}{b}", "operator": symbol, "operands": (a, b), "rhs": rhs}


def _sample_n_examples(
    rng: random.Random, symbol: str, family: str, n: int, max_resamples: int = 20
) -> list[dict]:
    """Sample n valid examples for (symbol, family). Returns fewer if max_resamples exceeded."""
    examples: list[dict] = []
    attempts = 0
    while len(examples) < n and attempts < max_resamples * n:
        attempts += 1
        ex = _sample_example(rng, symbol, family)
        if ex is not None:
            examples.append(ex)
    return examples


def sample_puzzle(
    seed: int,
    mode: str,
    k_examples: int,
    operator_symbol: str,
    operator_family: str,
    seen_symbol_pool: Iterable[str] | None = None,
    all_families: Iterable[str] | None = None,
    multi_op: bool = True,
    max_resamples: int = 20,
) -> dict:
    """Sample one puzzle. Raises ValueError if we cannot produce k valid examples.

    When multi_op=True and mode='deduce', the example block mixes probe-operator
    examples with distractor examples (different symbols, random families), matching
    the real puzzle distribution where 92% of puzzles show multiple operators.
    """
    rng = random.Random(seed)
    if mode not in ("deduce", "guess"):
        raise ValueError(f"unknown mode {mode!r}")
    if operator_family not in FAMILIES:
        raise ValueError(f"unknown family {operator_family!r}")

    fam_pool = list(all_families) if all_families else gym_families()
    sym_pool = list(_DEFAULT_SYMBOLS)

    if mode == "deduce" and multi_op and k_examples >= 2:
        # Multi-operator deduce: 1-2 probe examples + distractor examples
        n_probe = rng.randint(1, min(2, k_examples - 1))
        n_distractors = k_examples - n_probe

        probe_examples = _sample_n_examples(rng, operator_symbol, operator_family, n_probe, max_resamples)
        if len(probe_examples) < 1:
            raise ValueError(f"could not sample probe examples for family {operator_family!r}")

        distractor_pool = [s for s in sym_pool if s != operator_symbol]
        distractor_examples: list[dict] = []
        attempts = 0
        while len(distractor_examples) < n_distractors and attempts < max_resamples * n_distractors:
            attempts += 1
            d_sym = rng.choice(distractor_pool)
            d_fam = rng.choice(fam_pool)
            ex = _sample_example(rng, d_sym, d_fam)
            if ex is not None:
                distractor_examples.append(ex)

        examples = probe_examples + distractor_examples
        rng.shuffle(examples)

    else:
        # Original single-operator deduce, or guess mode
        examples = []
        attempts = 0
        while len(examples) < k_examples and attempts < max_resamples * k_examples:
            attempts += 1
            if mode == "deduce":
                sym = operator_symbol
            else:
                pool = list(seen_symbol_pool or [s for s in sym_pool if s != operator_symbol])
                sym = rng.choice(pool)
            ex = _sample_example(rng, sym, operator_family)
            if ex is None:
                continue
            examples.append(ex)
        if len(examples) < k_examples:
            raise ValueError(f"could not sample {k_examples} valid examples for family {operator_family!r}")

    # Sample the probe (ensure family is defined on operands)
    for _ in range(max_resamples):
        a, b = _sample_operand(rng), _sample_operand(rng)
        answer = FAMILIES[operator_family].apply(a, b)
        if answer is not None:
            break
    else:
        raise ValueError(f"could not sample valid probe for family {operator_family!r}")

    probe_lhs = f"{a}{operator_symbol}{b}"
    prompt = (
        _FRAME
        + "\n".join(f"{ex['lhs']} = {ex['rhs']}" for ex in examples)
        + f"\nNow, determine the result for: {probe_lhs}"
    )

    return {
        "prompt": prompt,
        "answer": answer,
        "subtype": mode,
        "k_examples": k_examples,
        "examples": examples,
        "probe_lhs": probe_lhs,
        "probe_operator": operator_symbol,
        "probe_operands": (a, b),
        "operator_family": operator_family,
    }


def generate_corpus(
    n: int,
    out_path: str,
    seed: int = 0,
    families: Iterable[str] | None = None,
    symbols: Iterable[str] | None = None,
    guess_fraction: float = 0.2,
    k_range: tuple[int, int] = (3, 5),
    multi_op: bool = True,
) -> dict:
    """Generate *n* puzzles, write JSONL, return summary stats.

    multi_op=True (default): deduce puzzles use mixed-operator example blocks,
    matching the real distribution (92% of real puzzles have multiple operators).
    """
    rng = random.Random(seed)
    fam_pool = list(families) if families else gym_families()
    sym_pool = list(symbols) if symbols else list(_DEFAULT_SYMBOLS)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    n_written = 0
    n_failed = 0
    family_counter: dict[str, int] = {}
    subtype_counter: dict[str, int] = {"deduce": 0, "guess": 0}

    with open(out_path, "w") as f:
        for i in range(n):
            family = rng.choice(fam_pool)
            symbol = rng.choice(sym_pool)
            mode = "guess" if rng.random() < guess_fraction else "deduce"
            k = rng.randint(*k_range)
            try:
                puzzle = sample_puzzle(
                    seed=seed * 1_000_000 + i,
                    mode=mode,
                    k_examples=k,
                    operator_symbol=symbol,
                    operator_family=family,
                    all_families=fam_pool,
                    multi_op=multi_op,
                )
            except ValueError:
                n_failed += 1
                continue
            puzzle["id"] = f"synth_{seed:04d}_{i:06d}"
            f.write(json.dumps(puzzle) + "\n")
            n_written += 1
            family_counter[family] = family_counter.get(family, 0) + 1
            subtype_counter[mode] += 1

    return {
        "n_written": n_written,
        "n_failed": n_failed,
        "out_path": out_path,
        "family_counter": family_counter,
        "subtype_counter": subtype_counter,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--guess-fraction", type=float, default=0.2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-multi-op", action="store_true",
                    help="Disable multi-operator example blocks (legacy single-op behavior)")
    args = ap.parse_args()
    stats = generate_corpus(
        n=args.n, out_path=args.out, seed=args.seed,
        guess_fraction=args.guess_fraction,
        multi_op=not args.no_multi_op,
    )
    print(f"wrote {stats['n_written']} puzzles to {args.out} (failed: {stats['n_failed']})")
    print("subtype counter:", stats["subtype_counter"])
    print("top families:", sorted(stats["family_counter"].items(), key=lambda kv: -kv[1])[:5])


if __name__ == "__main__":
    main()
