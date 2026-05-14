"""Digit-equation rule verifier (covers both deduce and guess variants).

Each example is `<a><op><b> = <result>`. We group examples by operator
symbol and, for each group, search a small rule vocabulary for one rule
that fits every (a, b) -> result pair. To answer the query, we look up
the query's operator's rule; if the operator was unseen (guess variant),
we default to abs-diff (the conventional fallback).
"""
from __future__ import annotations

import re
from typing import Callable

Rule = Callable[[int, int], int]


def _rule_vocabulary() -> dict[str, Rule]:
    return {
        "add": lambda a, b: a + b,
        "sub": lambda a, b: a - b,
        "absdiff": lambda a, b: abs(a - b),
        "mul": lambda a, b: a * b,
        "concat_ab": lambda a, b: int(f"{a}{b}"),
        "concat_ba": lambda a, b: int(f"{b}{a}"),
        "reverse_a_concat_b": lambda a, b: int(f"{int(str(a)[::-1])}{b}"),
        "a_concat_reverse_b": lambda a, b: int(f"{a}{int(str(b)[::-1])}"),
        "reverse_sum": lambda a, b: int(str(a + b)[::-1]),
        "sum_then_double": lambda a, b: 2 * (a + b),
        "first_minus_second_digits": lambda a, b: abs(int(str(a)[0]) - int(str(b)[0])),
        "ab_xor": lambda a, b: a ^ b,
    }


_VOCAB = _rule_vocabulary()
_DEFAULT_GUESS_RULE = "absdiff"

_LINE_RE = re.compile(
    r"^\s*(\d+)\s*([\/\\\|\?\@\!\#\$\%\^\&\*\(\)\[\]\{\}\<\>\+\-\_\=]+)\s*(\d+)\s*$"
)


def _parse_line(line: str) -> tuple[str, str, str] | None:
    """Return (a_str, op, b_str) preserving original digit widths."""
    m = _LINE_RE.match(line)
    if not m:
        return None
    return m.group(1), m.group(2), m.group(3)


# Concat-style rules need string-aware evaluation to preserve leading zeros
# in the original operand digit-widths. The int rules in _VOCAB happen to
# coincide with these for non-leading-zero inputs.
_CONCAT_STR_RULES: dict[str, Callable[[str, str], str]] = {
    "concat_ab": lambda a, b: f"{a}{b}",
    "concat_ba": lambda a, b: f"{b}{a}",
    "reverse_a_concat_b": lambda a, b: f"{a[::-1]}{b}",
    "a_concat_reverse_b": lambda a, b: f"{a}{b[::-1]}",
}


def _eval_rule(name: str, a_str: str, b_str: str) -> str | None:
    """Evaluate rule, preferring string-aware form for concat-style rules."""
    if name in _CONCAT_STR_RULES:
        try:
            return _CONCAT_STR_RULES[name](a_str, b_str)
        except Exception:
            return None
    rule = _VOCAB[name]
    try:
        return str(rule(int(a_str), int(b_str)))
    except Exception:
        return None


def _fit_rule(pairs: list[tuple[str, str, str]]) -> str | None:
    """pairs: list of (a_str, b_str, result_str). Match by string equality."""
    for name in _VOCAB.keys():
        ok = True
        for a_s, b_s, r_s in pairs:
            got = _eval_rule(name, a_s, b_s)
            if got is None or got != r_s:
                ok = False
                break
        if ok:
            return name
    return None


def apply(examples: list[tuple[str, str]], query: str) -> str | None:
    # examples: list of (lhs_string e.g. "12|34", result_string e.g. "1234")
    grouped: dict[str, list[tuple[str, str, str]]] = {}
    for lhs, rhs in examples:
        result_str = rhs.strip()
        if not result_str.lstrip("-").isdigit():
            return None
        parsed = _parse_line(lhs.strip())
        if parsed is None:
            return None
        a_s, op, b_s = parsed
        grouped.setdefault(op, []).append((a_s, b_s, result_str))

    fitted: dict[str, str] = {}
    for op, pairs in grouped.items():
        rule_name = _fit_rule(pairs)
        if rule_name is None:
            return None
        fitted[op] = rule_name

    # Parse query
    q = query if "=" not in query else query.split("=")[0]
    qparsed = _parse_line(q)
    if qparsed is None:
        return None
    qa_s, qop, qb_s = qparsed
    rule_name = fitted.get(qop, _DEFAULT_GUESS_RULE)
    return _eval_rule(rule_name, qa_s, qb_s)


def verify(examples: list[tuple[str, str]], query: str, candidate: str) -> bool:
    out = apply(examples, query)
    if out is None:
        return False
    return out.strip() == candidate.strip()
