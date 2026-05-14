"""Symbolic-equation verifier (covers cryptarithm_deduce + cryptarithm_guess).

Cryptarithm = eq_numeric with a symbol-alphabet AND a hidden symbol<->digit
bijection. Strategy:
  1. Collect every distinct non-operator symbol across examples + query.
  2. Search bijections (symbol -> digit 0..9) constrained by example results
     interpreted through some rule from the eq_numeric rule vocabulary.
  3. The first bijection-rule combo that fits ALL examples wins.
  4. Apply the rule to the query's decoded operands; re-encode the integer
     result via the inverse bijection.

For `guess` variants where the query operator is unseen, default to abs-diff.

This is a deliberately small search; expand operator vocabulary or rule
vocabulary later if real-puzzle coverage on the holdout is too low.
"""
from __future__ import annotations

import re
from itertools import permutations
from typing import Callable

from .eq_numeric import _rule_vocabulary  # reuse

_VOCAB = _rule_vocabulary()
_DEFAULT_GUESS_RULE = "absdiff"

_OP_CHARS = "/\\|?@!#$%^&*()[]{}<>+-_="
_OP_CHAR_SET = set(_OP_CHARS)
_LHS_RE = re.compile(rf"^\s*(\S+?)([{re.escape(_OP_CHARS)}]+)(\S+?)\s*$")


def _parse_lhs(lhs: str) -> tuple[str, str, str] | None:
    m = _LHS_RE.match(lhs.strip())
    if not m:
        return None
    a, op, b = m.group(1), m.group(2), m.group(3)
    # Both operands must be symbol strings (no digits, no whitespace, no op chars)
    if any(ch in _OP_CHAR_SET for ch in a + b):
        return None
    return a, op, b


def _all_symbols(examples: list[tuple[str, str]], query: str) -> list[str]:
    syms: set[str] = set()
    for lhs, rhs in examples:
        p = _parse_lhs(lhs)
        if p:
            syms.update(p[0])
            syms.update(p[2])
        syms.update(c for c in rhs if not c.isspace())
    qp = _parse_lhs(query)
    if qp:
        syms.update(qp[0])
        syms.update(qp[2])
    return sorted(syms)


def _decode(s: str, mapping: dict[str, int]) -> int | None:
    try:
        return int("".join(str(mapping[c]) for c in s))
    except (KeyError, ValueError):
        return None


def _encode(n: int, inv: dict[int, str]) -> str | None:
    try:
        return "".join(inv[int(d)] for d in str(abs(n)))
    except KeyError:
        return None


def _try_bijection(
    examples: list[tuple[str, str]], mapping: dict[str, int], rule_lookup: dict[str, str]
) -> bool:
    for lhs, rhs in examples:
        p = _parse_lhs(lhs)
        if p is None:
            return False
        a_s, op, b_s = p
        a, b = _decode(a_s, mapping), _decode(b_s, mapping)
        if a is None or b is None:
            return False
        rule_name = rule_lookup.get(op, _DEFAULT_GUESS_RULE)
        rule = _VOCAB[rule_name]
        try:
            result_int = rule(a, b)
        except Exception:
            return False
        inv = {v: k for k, v in mapping.items()}
        result_str = _encode(result_int, inv)
        if result_str is None or result_str != rhs.strip():
            return False
    return True


def _fit(examples: list[tuple[str, str]], query: str) -> tuple[dict[str, int], dict[str, str]] | None:
    syms = _all_symbols(examples, query)
    if len(syms) > 10:
        return None  # bijection requires <=10 distinct symbols
    # Distinct operators across examples
    ops_seen: set[str] = set()
    for lhs, _ in examples:
        p = _parse_lhs(lhs)
        if p:
            ops_seen.add(p[1])
    rule_choices = list(_VOCAB.keys())
    # Iterate non-zero digits first so the natural a=1,b=2,... bijection is
    # preferred over equally-valid alternatives that happen to assign 0 early.
    # This matches the standard cryptarithm convention (no leading zero) and
    # disambiguates queries whose result depends on the specific bijection.
    digits = [1, 2, 3, 4, 5, 6, 7, 8, 9, 0]
    # Try every assignment of one rule per seen operator
    from itertools import product

    for rule_assign in product(rule_choices, repeat=len(ops_seen)):
        rule_lookup = dict(zip(ops_seen, rule_assign))
        for perm in permutations(digits, len(syms)):
            mapping = dict(zip(syms, perm))
            if _try_bijection(examples, mapping, rule_lookup):
                return mapping, rule_lookup
    return None


def apply(examples: list[tuple[str, str]], query: str) -> str | None:
    fit = _fit(examples, query)
    if fit is None:
        return None
    mapping, rule_lookup = fit
    qp = _parse_lhs(query)
    if qp is None:
        return None
    qa_s, qop, qb_s = qp
    qa, qb = _decode(qa_s, mapping), _decode(qb_s, mapping)
    if qa is None or qb is None:
        return None
    rule_name = rule_lookup.get(qop, _DEFAULT_GUESS_RULE)
    rule = _VOCAB[rule_name]
    try:
        result_int = rule(qa, qb)
    except Exception:
        return None
    inv = {v: k for k, v in mapping.items()}
    return _encode(result_int, inv)


def verify(examples: list[tuple[str, str]], query: str, candidate: str) -> bool:
    out = apply(examples, query)
    if out is None:
        return False
    return out.strip() == candidate.strip()
