"""Cryptarithm solver — finds the unique (operator, symbol→digit map) that
satisfies every example, then applies it to the query.

Three solving strategies, tried in order:

1. Operator-inference (Template A, ~50% of real puzzles): LHS contains digits
   and a single consistent non-digit separator symbol. The separator is the
   operator; check each GRAMMAR operator until one fits all examples.

2. Z3 non-bijective (Template B with >10 distinct symbols, ~50% of puzzles):
   LHS contains only symbols (no digits). Each symbol gets a Z3 Int in [0,9]
   without a bijection constraint, allowing multiple symbols to share a digit.

3. Bijection search (original, ≤10 distinct symbols): exhaustive permutation
   over digit assignments with a required bijection.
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


# ---------------------------------------------------------------------------
# Extension 1 — Operator-inference mode (Template A)
# ---------------------------------------------------------------------------

def _lhs_has_digits(lhs: str) -> bool:
    return any(c.isdigit() for c in lhs)


def _is_pure_digit_string(s: str) -> bool:
    return bool(s) and all(c.isdigit() for c in s)


def _try_operator_inference_mode(
    examples: list[tuple[str, str]],
    query_operands_str: str,
    time_limit_ms: int,
    start: float,
) -> SolveResult | None:
    """Try Template A: LHS has digits + one consistent operator symbol per example.

    Returns a SolveResult if this mode applies, else None.
    """
    import time

    # All LHS must contain at least one digit
    if not all(_lhs_has_digits(lhs) for lhs, _ in examples):
        return None

    # Collect non-digit, non-space characters present in EVERY example LHS
    # These are candidate operator symbols (must be present in all examples)
    per_lhs_nondigit: list[set[str]] = []
    for lhs, _ in examples:
        chars = {c for c in lhs if not c.isdigit() and c != " "}
        per_lhs_nondigit.append(chars)

    # Intersection: candidates must appear in every LHS
    if not per_lhs_nondigit:
        return None
    candidate_seps = per_lhs_nondigit[0]
    for s in per_lhs_nondigit[1:]:
        candidate_seps = candidate_seps & s

    if not candidate_seps:
        return None

    # For each candidate separator, check if splitting gives exactly 2 pure-digit parts
    valid_seps: list[str] = []
    for sep in candidate_seps:
        ok = True
        for lhs, rhs in examples:
            parts = lhs.split(sep)
            if len(parts) != 2:
                ok = False
                break
            a, b = parts[0].strip(), parts[1].strip()
            if not _is_pure_digit_string(a) or not _is_pure_digit_string(b):
                ok = False
                break
            if not _is_pure_digit_string(rhs.strip()):
                ok = False
                break
        if ok:
            valid_seps.append(sep)

    if not valid_seps:
        return None

    # Also validate the query uses one of the valid seps
    valid_seps = [sep for sep in valid_seps if sep in query_operands_str]
    if not valid_seps:
        return None

    # Try all operators for each valid separator
    matching_answers: list[tuple[str, str, str]] = []  # (answer, op_name, sep)
    for sep in valid_seps:
        parsed_examples: list[tuple[int, int, int]] = []
        for lhs, rhs in examples:
            parts = lhs.split(sep)
            a, b = int(parts[0].strip()), int(parts[1].strip())
            r = int(rhs.strip())
            parsed_examples.append((a, b, r))

        for op in GRAMMAR:
            if (time.monotonic() - start) * 1000 > time_limit_ms:
                break
            if op.arity != 2:
                continue
            ok = True
            for a, b, r in parsed_examples:
                try:
                    if op.compute([a, b]) != r:
                        ok = False
                        break
                except (ValueError, ZeroDivisionError):
                    ok = False
                    break
            if ok:
                # Apply to query
                qparts = query_operands_str.split(sep)
                if len(qparts) == 2:
                    qa, qb = int(qparts[0].strip()), int(qparts[1].strip())
                    try:
                        ans = str(op.compute([qa, qb]))
                        matching_answers.append((ans, op.name, sep))
                    except (ValueError, ZeroDivisionError):
                        pass

    elapsed_ms = int((time.monotonic() - start) * 1000)

    if not matching_answers:
        return None  # Let fallthrough handle it

    distinct_answers = {a for a, _, _ in matching_answers}
    distinct_ops = {op_name for _, op_name, _ in matching_answers}
    sig = "+".join(sorted(distinct_ops))

    if len(distinct_answers) == 1:
        return SolveResult(
            outcome=Outcome.UNIQUE,
            answer=next(iter(distinct_answers)),
            rule_signature=f"infer:{sig}",
            candidate_count=len(matching_answers),
            elapsed_ms=elapsed_ms,
        )

    return SolveResult(
        outcome=Outcome.AMBIGUOUS,
        answer=None,
        rule_signature=f"infer:{sig}",
        candidate_count=len(matching_answers),
        elapsed_ms=elapsed_ms,
    )


# ---------------------------------------------------------------------------
# Extension 2 — Z3 non-bijective mode (Template B, >10 symbols)
# ---------------------------------------------------------------------------

def _lhs_has_no_digits(examples: list[tuple[str, str]]) -> bool:
    return all(not any(c.isdigit() for c in lhs) for lhs, _ in examples)


def _symbols_to_int_z3(sym_vars: list, digits: list[str]):
    """Build Z3 expression for the integer value of a digit sequence."""
    import z3
    result = z3.IntVal(0)
    for i, ch in enumerate(digits):
        place = len(digits) - 1 - i
        result = result + sym_vars[ch] * (10 ** place)
    return result


def _try_z3_non_bijective_mode(
    examples: list[tuple[str, str]],
    query_operands_str: str,
    symbols: list[str],
    operand_separator: str | None,
    time_limit_ms: int,
    start: float,
) -> SolveResult | None:
    """Try Template B with Z3: symbol→digit mapping, non-bijective, >10 symbols.

    Returns SolveResult if this mode should be used, else None.
    """
    import time

    # Only kick in when LHS is all symbols (no digits) and symbol count is in range
    if not _lhs_has_no_digits(examples):
        return None
    if not (4 <= len(symbols) <= 16):
        return None

    try:
        import z3
    except ImportError:
        return None

    # Build Z3 variables: one Int per distinct symbol
    sym_vars: dict[str, object] = {s: z3.Int(f"sym_{i}") for i, s in enumerate(symbols)}

    matching_answers: list[tuple[str, str]] = []  # (answer, op_name)

    for op in GRAMMAR:
        if (time.monotonic() - start) * 1000 > time_limit_ms:
            break
        if op.arity != 2:
            continue

        solver = z3.Solver()
        z3.set_param("timeout", min(5000, max(500, time_limit_ms - int((time.monotonic() - start) * 1000))))

        # Domain constraints: each symbol in [0,9]
        for v in sym_vars.values():
            solver.add(v >= 0, v <= 9)

        # Leading-digit nonzero: first symbol of each operand and RHS must be nonzero.
        # Apply to examples AND the query so integer decoding stays consistent.
        # This is the standard cryptarithm no-leading-zeros constraint and prevents
        # degenerate solutions where leading zeros collapse multi-digit integers.
        leading_syms: set[str] = set()
        for lhs, rhs in examples:
            ops_preview = _split_operands(lhs, operand_separator)
            for part in ops_preview:
                if part and part[0] in sym_vars:
                    leading_syms.add(part[0])
            if rhs and rhs[0] in sym_vars:
                leading_syms.add(rhs[0])
        # Also include leading chars of the query operands
        for part in _split_operands(query_operands_str, operand_separator):
            if part and part[0] in sym_vars:
                leading_syms.add(part[0])
        for ls in leading_syms:
            solver.add(sym_vars[ls] >= 1)

        ok_structure = True
        for lhs, rhs in examples:
            operand_strs = _split_operands(lhs, operand_separator)
            if len(operand_strs) != 2:
                ok_structure = False
                break
            a_str, b_str = operand_strs[0], operand_strs[1]

            # Check all chars are in sym_vars
            for ch in a_str + b_str + rhs:
                if ch not in sym_vars:
                    ok_structure = False
                    break
            if not ok_structure:
                break

            a_int = _symbols_to_int_z3(sym_vars, list(a_str))
            b_int = _symbols_to_int_z3(sym_vars, list(b_str))
            rhs_int = _symbols_to_int_z3(sym_vars, list(rhs))

            # Encode operator constraint
            # For arithmetic ops we can express directly; for concat/reverse_concat
            # we need length-aware encoding.
            op_base = op.name.replace("_reverse_result", "")

            if op_base == "add":
                computed = a_int + b_int
            elif op_base == "sub":
                computed = a_int - b_int
            elif op_base == "mul":
                computed = a_int * b_int
            elif op_base == "abs_diff":
                diff = a_int - b_int
                # abs via auxiliary: |a-b| = max(diff, -diff)
                abs_var = z3.Int(f"abs_diff_{id(lhs)}")
                solver.add(abs_var >= diff, abs_var >= -diff)
                solver.add(z3.Or(abs_var == diff, abs_var == -diff))
                computed = abs_var
            elif op_base == "concat":
                # concat(a, b): result has len(a_str)+len(b_str) digits
                # encoded as a * 10^len(b) + b
                computed = a_int * (10 ** len(b_str)) + b_int
            elif op_base == "reverse_concat":
                # reverse_concat(a,b) = concat(b,a) = b*10^len(a)+a
                computed = b_int * (10 ** len(a_str)) + a_int
            elif op_base == "digit_xor":
                # digit_xor is complex; skip in Z3 mode
                ok_structure = False
                break
            elif op_base in ("floordiv", "mod"):
                # Non-linear; skip in Z3 to keep it tractable
                ok_structure = False
                break
            else:
                ok_structure = False
                break

            if op.result_transform == "reverse":
                # Reversing integer encoding is complex in Z3; skip
                ok_structure = False
                break

            solver.add(computed == rhs_int)

        if not ok_structure:
            continue

        result = solver.check()
        if result != z3.sat:
            continue

        model = solver.model()
        mapping: dict[str, int] = {}
        for s, v in sym_vars.items():
            val = model[v]
            mapping[s] = int(str(val)) if val is not None else 0

        # Apply to query
        operand_strs = _split_operands(query_operands_str, operand_separator)
        if len(operand_strs) != 2:
            continue
        a_str, b_str = operand_strs[0], operand_strs[1]
        a_decoded = _decode(a_str, mapping)
        b_decoded = _decode(b_str, mapping)
        if a_decoded is None or b_decoded is None:
            continue
        try:
            ans = str(op.compute([a_decoded, b_decoded]))
            matching_answers.append((ans, op.name))
        except (ValueError, ZeroDivisionError):
            continue

    elapsed_ms = int((time.monotonic() - start) * 1000)

    if not matching_answers:
        return None

    distinct_answers = {a for a, _ in matching_answers}
    distinct_ops = {op_name for _, op_name in matching_answers}
    sig = "+".join(sorted(distinct_ops))

    if len(distinct_answers) == 1:
        return SolveResult(
            outcome=Outcome.UNIQUE,
            answer=next(iter(distinct_answers)),
            rule_signature=f"z3:{sig}",
            candidate_count=len(matching_answers),
            elapsed_ms=elapsed_ms,
        )

    return SolveResult(
        outcome=Outcome.AMBIGUOUS,
        answer=None,
        rule_signature=f"z3:{sig}",
        candidate_count=len(matching_answers),
        elapsed_ms=elapsed_ms,
    )


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def solve(
    examples: list[tuple[str, str]],
    query_operands_str: str,
    operand_separator: str | None = None,
    time_limit_ms: int = 10_000,
) -> SolveResult:
    """Find the unique (operator, mapping) that satisfies all examples.

    Dispatch order:
      1. Operator-inference mode  (Template A: LHS has digits + operator sep)
      2. Z3 non-bijective mode    (Template B: >10 symbols, no digits in LHS)
      3. Bijection search         (original: ≤10 distinct symbols)
    """
    import time
    start = time.monotonic()

    # --- Mode 1: operator-inference ---
    result = _try_operator_inference_mode(examples, query_operands_str, time_limit_ms, start)
    if result is not None:
        return result

    # Compute symbols for modes 2 and 3
    # Exclude digits, spaces, and the operand separator (it's structural, not a symbol)
    _sep_chars: set[str] = set(operand_separator) if operand_separator else set()
    all_text = [lhs for lhs, _ in examples] + [rhs for _, rhs in examples] + [query_operands_str]
    symbols = [c for c in _distinct_symbols(all_text)
               if not c.isdigit() and c != " " and c not in _sep_chars]

    # --- Mode 2: Z3 non-bijective (>10 symbols or pure-symbol LHS) ---
    if len(symbols) > 10 or (symbols and _lhs_has_no_digits(examples) and len(symbols) >= 4):
        result = _try_z3_non_bijective_mode(
            examples, query_operands_str, symbols, operand_separator, time_limit_ms, start
        )
        if result is not None:
            return result

    # --- Mode 3: bijection search (original) ---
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
            result_val = op.compute(operand_ints)
        except (ValueError, ZeroDivisionError):
            continue
        encoded = str(result_val)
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
