"""Cryptarithm puzzle parser — mixed-operator aware.

Tokenization assumption: operator chars are EXACTLY {+, -, *, /, %, |, &, ^, <, >}.
Everything else (printable non-whitespace) is a digit-symbol.

Some real puzzles have NO operator char in their query line (8/164 in cryptarithm_guess,
where the operator is itself a substituted symbol). Callers should handle the
case where Query.operator is None.
"""
from __future__ import annotations
from dataclasses import dataclass


OP_CHARS = set("+-*/%|&^<>")
_QUERY_MARKER = "Now, determine the result for:"


@dataclass
class Equation:
    operator: str
    operands_sym: list[str]
    rhs_sym: str


@dataclass
class Query:
    operator: str | None  # None if the query line has no plain-ASCII op char
    operands_sym: list[str]  # The full query LHS as a single string if operator is None


@dataclass
class ParsedPuzzle:
    examples: list[Equation]
    query: Query


def _tokenize_side(side: str) -> tuple[list[str], str | None]:
    """Return (operand_chunks, operator_char) for one LHS or query side.

    Disambiguation when multiple op chars appear:
    1. Prefer the unique op char whose position splits 'side' into two
       equal-length non-empty operands (balanced-split rule).
    2. If no such position exists (e.g. odd-length or all-op-char sides),
       fall back to picking the last op char.
    """
    candidates = [(i, c) for i, c in enumerate(side) if c in OP_CHARS]
    if not candidates:
        return [side], None
    if len(candidates) == 1:
        i, op = candidates[0]
        return [side[:i], side[i + 1 :]], op
    # >1 op char: prefer the position that yields two equal-length non-empty parts
    balanced = [
        (i, c)
        for i, c in candidates
        if len(side[:i]) == len(side[i + 1 :]) and len(side[:i]) > 0
    ]
    if balanced:
        i, op = balanced[0]
        return [side[:i], side[i + 1 :]], op
    # Fallback: pick last op char
    i, op = candidates[-1]
    chunks = side.split(op)
    return chunks, op


def _parse_equation_line(line: str) -> Equation | None:
    if "=" not in line:
        return None
    lhs, _, rhs = line.partition("=")
    lhs = lhs.strip()
    rhs = rhs.strip()
    operands, op = _tokenize_side(lhs)
    if op is None:
        return None  # Phase-0 simplification: skip concat-only example lines
    return Equation(operator=op, operands_sym=operands, rhs_sym=rhs)


def parse_puzzle(text: str) -> ParsedPuzzle:
    if _QUERY_MARKER not in text:
        raise ValueError(f"Puzzle text missing query marker '{_QUERY_MARKER}'")
    example_block, _, query_block = text.partition(_QUERY_MARKER)

    examples: list[Equation] = []
    for line in example_block.splitlines():
        line = line.strip()
        if not line or "=" not in line:
            continue
        if line.startswith("In Alice") or line.startswith("Below are"):
            continue
        eq = _parse_equation_line(line)
        if eq is not None:
            examples.append(eq)

    query_text = query_block.strip().splitlines()[0].strip() if query_block.strip() else ""
    operands, op = _tokenize_side(query_text)
    # op may be None — that's OK; caller handles it
    query = Query(operator=op, operands_sym=operands)

    return ParsedPuzzle(examples=examples, query=query)
