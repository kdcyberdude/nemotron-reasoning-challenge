#!/usr/bin/env python3
"""
Synthetic bit-manipulation problem generator.

Generates random 8-bit transformation problems.  Each problem has N_EXAMPLES
(input_hex, output_hex) training pairs plus one question/answer pair.
The underlying mapping is 8 independent boolean expressions — one per output
bit — built by a random recursive process.  The depth of each expression
emerges naturally; you don't control it.

After generation the script prints the actual expression-depth distribution
so you can see what complexity mix appeared in the batch.

Usage:
  uv run generate_synthetic_bit_manip.py --count 200 --output synthetic.jsonl
  uv run generate_synthetic_bit_manip.py --count 1000 --examples 9 --seed 7
  uv run generate_synthetic_bit_manip.py --count 50  --show-expr

Options:
  --count     K   Number of problems to generate  [default: 100]
  --examples  E   Training examples per problem   [default: 7]
  --output  PATH  Output JSONL                    [default: synthetic.jsonl]
  --seed      S   Random seed                     [default: 42]
  --show-expr     Include expression strings in output (for inspection)
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path


# ── Expression tree ───────────────────────────────────────────────────────────

@dataclass
class Expr:
    op:   str               # CONST | VAR | NOT | AND | OR | XOR
    args: list = field(default_factory=list)

    def eval(self, x: int) -> int:
        """Return a single bit (0/1) for 8-bit input x."""
        if self.op == "CONST": return self.args[0]
        if self.op == "VAR":   return (x >> self.args[0]) & 1
        if self.op == "NOT":   return 1 - self.args[0].eval(x)
        if self.op == "AND":   return self.args[0].eval(x) & self.args[1].eval(x)
        if self.op == "OR":    return self.args[0].eval(x) | self.args[1].eval(x)
        if self.op == "XOR":   return self.args[0].eval(x) ^ self.args[1].eval(x)
        raise ValueError(f"Unknown op: {self.op}")

    def depth(self) -> int:
        """Number of operator levels (leaves = 0)."""
        if self.op in ("CONST", "VAR"):
            return 0
        return 1 + max(
            (a.depth() if isinstance(a, Expr) else 0) for a in self.args
        )

    def to_str(self) -> str:
        if self.op == "CONST": return str(self.args[0])
        if self.op == "VAR":   return f"i{self.args[0]}"
        if self.op == "NOT":   return f"NOT({self.args[0].to_str()})"
        return f"{self.op}({self.args[0].to_str()}, {self.args[1].to_str()})"


def _rand_leaf(n_bits: int = 8) -> Expr:
    return Expr("VAR", [random.randint(0, n_bits - 1)])


def _rand_expr(n_bits: int = 8, _budget: int = 6) -> Expr:
    """
    Build a random boolean expression.
    At each step there is a rising chance of producing a leaf as the recursion
    budget drops.  Depth emerges from random choices — most expressions land at
    depth 1-4; deeper structures appear occasionally.  The budget cap prevents
    runaway stack depth.
    """
    # Probability of stopping increases as budget shrinks
    stop_p = 0.35 + (6 - _budget) * 0.12   # 0.35 at budget=6 → 0.95 at budget=1
    if _budget <= 0 or random.random() < stop_p:
        return _rand_leaf(n_bits)
    op = random.choice(("NOT", "AND", "OR", "XOR", "AND", "OR", "XOR"))
    b = _budget - 1
    if op == "NOT":
        return Expr("NOT", [_rand_expr(n_bits, b)])
    return Expr(op, [_rand_expr(n_bits, b), _rand_expr(n_bits, b)])


def _make_output_fns(n_bits: int = 8) -> list[Expr]:
    """
    Return n_bits independent non-trivial boolean expressions.
    Retries if the full output function is degenerate (all bits constant).
    """
    for _ in range(30):
        fns = [_rand_expr(n_bits) for _ in range(n_bits)]
        # At least one output bit must vary across inputs
        if any(
            len({fn.eval(x) for x in random.sample(range(256), 16)}) > 1
            for fn in fns
        ):
            return fns
    return [_rand_expr(n_bits) for _ in range(n_bits)]


def _compute_output(fns: list[Expr], x: int) -> int:
    result = 0
    for i, fn in enumerate(fns):
        result |= fn.eval(x) << i
    return result


def _hex8(v: int) -> str:
    return hex(v & 0xFF)


def _make_problem(fns: list[Expr], n_examples: int, show_expr: bool) -> dict:
    pool = random.sample(range(256), n_examples + 1)
    q_input  = pool[-1]
    ex_pairs = [(pool[i], _compute_output(fns, pool[i])) for i in range(n_examples)]
    q_output = _compute_output(fns, q_input)

    ex_lines = "\n".join(f"  {_hex8(x)} → {_hex8(y)}" for x, y in ex_pairs)
    prompt = (
        f"Given these input-output pairs for an 8-bit transformation:\n"
        f"{ex_lines}\n\n"
        f"What is the output for input {_hex8(q_input)}?"
    )

    rec = {
        "category": "synthetic_bit_manipulation",
        "prompt":   prompt,
        "question": _hex8(q_input),
        "answer":   _hex8(q_output),
        "examples": [(_hex8(x), _hex8(y)) for x, y in ex_pairs],
        # actual expression depth per output bit — mirrors what the op tree tracks
        "bit_depths": [fn.depth() for fn in fns],
    }
    if show_expr:
        rec["expressions"] = [fn.to_str() for fn in fns]
    return rec


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--count",    type=int, default=100,           metavar="K")
    p.add_argument("--examples", type=int, default=7,             metavar="E")
    p.add_argument("--output",   type=str, default="synthetic.jsonl", metavar="PATH")
    p.add_argument("--seed",     type=int, default=42,            metavar="S")
    p.add_argument("--show-expr", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    if not 1 <= args.examples <= 255:
        print("--examples must be between 1 and 255", file=sys.stderr)
        sys.exit(1)

    print(f"Generating {args.count} problems ({args.examples} examples each) → {args.output}")

    depth_hist: Counter = Counter()   # expression depth → count of bit rules
    records = []

    for i in range(args.count):
        fns = _make_output_fns()
        rec = _make_problem(fns, args.examples, args.show_expr)
        rec["id"] = f"syn_{i:06d}"
        records.append(rec)
        for d in rec["bit_depths"]:
            depth_hist[d] += 1
        if (i + 1) % max(1, args.count // 10) == 0:
            print(f"  {i+1}/{args.count}", end="\r", flush=True)

    Path(args.output).write_text("\n".join(json.dumps(r) for r in records) + "\n")
    print(f"\nWrote {args.count} records to {args.output}")

    # Show what depth distribution naturally emerged
    total = sum(depth_hist.values())
    print(f"\nExpression depth distribution across {total} output bits:")
    for d in sorted(depth_hist):
        bar = "█" * int(depth_hist[d] / total * 40)
        print(f"  depth {d:2d}  {bar:40s}  {depth_hist[d]:5d}  ({depth_hist[d]/total*100:.1f}%)")


if __name__ == "__main__":
    main()
