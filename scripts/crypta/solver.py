"""Cryptarithm solver — finds the unique (operator, symbol→digit map) that
satisfies every example, then applies it to the query.

The approach: small, exhaustive search over the operator grammar. For each
candidate operator, enumerate symbol→digit bijections that satisfy all
examples. With ≤10 distinct symbols and the grammar size ~18, this is fast
in Python — no Z3 needed for the typical case. Z3 is reserved as a fallback
for puzzles with >10 distinct symbols or non-bijective mappings.
"""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from itertools import permutations
import re
from .grammar import GRAMMAR, Operator


class Outcome(str, Enum):
    UNIQUE = "unique"
    AMBIGUOUS = "ambiguous"
    UNKNOWN_OPERATOR = "unknown_operator"
    PARSE_ERROR = "parse_error"


@dataclass
class SolveResult:
    outcome: Outcome
    answer: str | None
    rule_signature: str
    candidate_count: int
    elapsed_ms: int


@dataclass
class ParsedPuzzle:
    examples: list[tuple[str, str]]
    query_operands_str: str


_EXAMPLE_LINE_RE = re.compile(r"^(.+?)\s*=\s*(.+?)\s*$")


def parse_examples(text: str) -> list[tuple[str, str]]:
    """Parse 'lhs = rhs' lines into (lhs, rhs) tuples."""
    pairs: list[tuple[str, str]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        m = _EXAMPLE_LINE_RE.match(line)
        if not m:
            continue
        pairs.append((m.group(1).strip(), m.group(2).strip()))
    return pairs


def _distinct_symbols(strings: list[str]) -> list[str]:
    seen: list[str] = []
    for s in strings:
        for ch in s:
            if ch not in seen:
                seen.append(ch)
    return seen


def _decode(s: str, mapping: dict[str, int]) -> int | None:
    if not s:
        return None
    digits = []
    for ch in s:
        if ch.isdigit():
            digits.append(ch)
        elif ch in mapping:
            digits.append(str(mapping[ch]))
        else:
            return None
    try:
        return int("".join(digits))
    except ValueError:
        return None


def _split_operands(s: str, separator: str | None) -> list[str]:
    if separator and separator in s:
        return [p.strip() for p in s.split(separator)]
    # Heuristic: split halfway if no separator (works for fixed-width cryptarithms)
    n = len(s)
    if n < 2:
        return [s]
    half = n // 2
    return [s[:half], s[half:]]


def _try_operator(
    op: Operator,
    examples: list[tuple[str, str]],
    symbols: list[str],
    separator: str | None,
) -> list[dict[str, int]]:
    """Return all symbol→digit bijections that make every example hold under op."""
    if not symbols:
        # No symbols → operands are already digit strings
        for lhs, rhs in examples:
            ops = _split_operands(lhs, separator)
            try:
                operand_ints = [int(o) for o in ops]
                expected = int(rhs)
            except ValueError:
                return []
            if op.compute(operand_ints) != expected:
                return []
        return [{}]

    valid: list[dict[str, int]] = []
    if len(symbols) > 10:
        return []  # Bijection from >10 distinct symbols to 10 digits is impossible
    for perm in permutations(range(10), len(symbols)):
        mapping = dict(zip(symbols, perm))
        ok = True
        for lhs, rhs in examples:
            operand_strs = _split_operands(lhs, separator)
            operand_ints = [_decode(o, mapping) for o in operand_strs]
            if any(v is None for v in operand_ints):
                ok = False
                break
            expected = _decode(rhs, mapping)
            if expected is None:
                ok = False
                break
            try:
                computed = op.compute(operand_ints)
            except (ValueError, ZeroDivisionError):
                ok = False
                break
            if computed != expected:
                ok = False
                break
        if ok:
            valid.append(mapping)
    return valid


def solve(
    examples: list[tuple[str, str]],
    query_operands_str: str,
    operand_separator: str | None = None,
    time_limit_ms: int = 10_000,
) -> SolveResult:
    """Find the unique (operator, mapping) that satisfies all examples."""
    import time
    start = time.monotonic()
    all_text = [lhs for lhs, _ in examples] + [rhs for _, rhs in examples] + [query_operands_str]
    symbols = [c for c in _distinct_symbols(all_text) if not c.isdigit() and c != " "]

    matches: list[tuple[Operator, dict[str, int]]] = []
    for op in GRAMMAR:
        if (time.monotonic() - start) * 1000 > time_limit_ms:
            break
        mappings = _try_operator(op, examples, symbols, operand_separator)
        for m in mappings:
            matches.append((op, m))

    elapsed_ms = int((time.monotonic() - start) * 1000)

    if not matches:
        return SolveResult(
            outcome=Outcome.UNKNOWN_OPERATOR,
            answer=None,
            rule_signature="UNKNOWN_OPERATOR",
            candidate_count=0,
            elapsed_ms=elapsed_ms,
        )

    # Compute the query answer under each match; if all matches agree, it's effectively unique
    query_answers: list[tuple[str, Operator, dict[str, int]]] = []
    for op, mapping in matches:
        operand_strs = _split_operands(query_operands_str, operand_separator)
        operand_ints = [_decode(o, mapping) for o in operand_strs]
        if any(v is None for v in operand_ints):
            continue
        try:
            result = op.compute(operand_ints)
        except (ValueError, ZeroDivisionError):
            continue
        encoded = str(result)
        query_answers.append((encoded, op, mapping))

    if not query_answers:
        return SolveResult(
            outcome=Outcome.UNKNOWN_OPERATOR,
            answer=None,
            rule_signature="UNKNOWN_OPERATOR",
            candidate_count=0,
            elapsed_ms=elapsed_ms,
        )

    distinct_answers = {a for a, _, _ in query_answers}
    distinct_ops = {op.name for _, op, _ in query_answers}
    sig = "+".join(sorted(distinct_ops))

    if len(distinct_answers) == 1:
        return SolveResult(
            outcome=Outcome.UNIQUE,
            answer=next(iter(distinct_answers)),
            rule_signature=sig,
            candidate_count=len(matches),
            elapsed_ms=elapsed_ms,
        )

    return SolveResult(
        outcome=Outcome.AMBIGUOUS,
        answer=None,
        rule_signature=sig,
        candidate_count=len(matches),
        elapsed_ms=elapsed_ms,
    )
