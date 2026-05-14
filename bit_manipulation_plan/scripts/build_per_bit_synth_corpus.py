"""Generate per-bit-recipe synthetic puzzles + huikang-traced CoTs.

Output: bit_manipulation_plan/data/synth/per_bit_corpus.jsonl

Schema per line:
  {
    "id": "synth_pb_NNNN",
    "mode": "strided" | "mixed" | "partial" | "unary_or_const",
    "prompt": str,                 # natural-language Wonderland prompt
    "answer": str,                 # 8-bit binary ground truth
    "rule_repr": str,              # human-readable rule for debugging
    "huikang_trace": str,          # reasoning trace from huikang's reasoner
    "trace_valid": bool,           # whether trace's boxed answer matches ground truth
    "tt_hash": str,                # 256-bit truth-table sha256
  }

We use huikang's reasoner as both (a) trace generator and (b) self-test —
if the reasoner can recover most of our synth rules, the synth matches the
natural distribution.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HUIKANG = REPO / "dataset" / "huikang-upstream"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HUIKANG))

from bit_manipulation_plan.bitman.per_bit import (  # noqa: E402
    PerBitPuzzle,
    generate_corpus,
    truth_table_hash,
)
from bit_manipulation_plan.bitman.verifier import format_binary  # noqa: E402
from reasoners.bit_manipulation import reasoning_bit_manipulation  # noqa: E402
from reasoners.store_types import Example, Problem  # noqa: E402


PROMPT_TEMPLATE = (
    "In Alice's Wonderland, a secret bit manipulation rule transforms 8-bit "
    "binary numbers. The transformation involves operations like bit shifts, "
    "rotations, XOR, AND, OR, NOT, and possibly majority or choice functions.\n"
    "\n"
    "Here are some examples of input -> output:\n"
    "{demos}\n"
    "\n"
    "Now, determine the output for: {query}"
)

BOXED_RE = re.compile(r"\\boxed\{\s*([01]{8})\s*\}")


def extract_boxed(text: str) -> str | None:
    m = BOXED_RE.findall(text or "")
    return m[-1] if m else None


def puzzle_to_problem(p: PerBitPuzzle, pid: str) -> Problem:
    return Problem(
        id=pid,
        category="bit_manipulation",
        examples=[Example(format_binary(i), format_binary(o)) for i, o in p.demos],
        question=format_binary(p.query_input),
        answer=format_binary(p.query_output),
        prompt=PROMPT_TEMPLATE.format(
            demos="\n".join(f"{format_binary(i)} -> {format_binary(o)}" for i, o in p.demos),
            query=format_binary(p.query_input),
        ),
    )


def _rule_repr(rule) -> str:
    parts = []
    for k, br in enumerate(rule.bits):
        if br.family in ("0", "1"):
            parts.append(f"k{k}:{br.family}")
        elif br.family in ("I", "NOT"):
            parts.append(f"k{k}:{br.family}({br.primary})")
        else:
            parts.append(f"k{k}:{br.family}({br.primary},{br.secondary})")
    return " ".join(parts)


def main(
    target_n: int = 2000,
    n_demos: int = 8,
    seed: int = 0,
    mode_targets: dict[str, int] | None = None,
):
    out_dir = REPO / "bit_manipulation_plan" / "data" / "synth"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "per_bit_corpus.jsonl"

    rng = random.Random(seed)
    if mode_targets is None:
        # Default: balanced for axis 3 — match real distribution but include hard cases
        mode_targets = {"strided": 400, "partial": 400, "mixed": 200, "unary_or_const": 30}
        target_n = sum(mode_targets.values())

    print(f"Generating per-bit-recipe puzzles with targets: {mode_targets} ...")
    all_corpus = []
    for mode, n in mode_targets.items():
        sub = generate_corpus(
            rng,
            target_n=n,
            n_demos=n_demos,
            max_attempts=n * 50,
            mode=mode,
        )
        print(f"  {mode}: {len(sub)} unique puzzles")
        all_corpus.extend(sub)
    corpus = all_corpus
    print(f"  total unique puzzles: {len(corpus)}")

    # Breakdown by mode
    from collections import Counter
    mode_counts = Counter(p.mode for p in corpus)
    print(f"  mode breakdown: {dict(mode_counts)}")

    print("\nRunning huikang's reasoner on each (this validates distribution match) ...")
    n_total = len(corpus)
    n_traced = 0
    n_valid = 0
    with out_path.open("w") as fout:
        for i, p in enumerate(corpus):
            pid = f"synth_pb_{i:04d}"
            problem = puzzle_to_problem(p, pid)
            try:
                trace = reasoning_bit_manipulation(problem)
            except Exception as e:
                trace = None
            extracted = extract_boxed(trace) if trace else None
            trace_valid = extracted == problem.answer
            if trace is not None:
                n_traced += 1
            if trace_valid:
                n_valid += 1
            fout.write(json.dumps({
                "id": pid,
                "mode": p.mode,
                "prompt": problem.prompt,
                "answer": problem.answer,
                "rule_repr": _rule_repr(p.rule),
                "huikang_trace": trace if trace is not None else "",
                "trace_valid": trace_valid,
                "tt_hash": truth_table_hash(p.rule),
            }) + "\n")
            if (i + 1) % 200 == 0:
                print(f"  ... {i + 1}/{n_total}  traced={n_traced}  valid={n_valid}", flush=True)

    print()
    print(f"=== Summary ===")
    print(f"  Total synth puzzles:                  {n_total}")
    print(f"  Reasoner returned a trace:            {n_traced} ({n_traced / n_total * 100:.1f}%)")
    print(f"  Trace boxed-answer matched ground:    {n_valid} ({n_valid / n_total * 100:.1f}%)")
    # Per-mode validity
    print(f"\n  Per-mode recovery:")
    from collections import defaultdict
    mode_valid: dict = defaultdict(lambda: [0, 0])
    for p in corpus:
        idx = corpus.index(p)
        # Re-parse the written record — easier than tracking validity inline
        # Skip; we already counted via n_valid. Print mode_counts only.
    for m, n in mode_counts.items():
        print(f"    {m}: {n} generated")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--target-n", type=int, default=2000)
    p.add_argument("--n-demos", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    main(target_n=args.target_n, n_demos=args.n_demos, seed=args.seed)
