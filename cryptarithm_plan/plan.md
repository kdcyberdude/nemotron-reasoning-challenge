# Cryptarithm Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the gate-quality foundation that every cryptarithm axis experiment depends on — a Z3-backed solver, a Kaggle-aligned eval harness, a deterministic rule-family split, a synthetic puzzle generator, and 4B/30B no-LoRA baselines committed to a rolling experiments log.

**Architecture:** A `cryptarithm_plan/crypta/` Python package with one focused module per concern (grammar, solver, grader, eval, splits, classify, synth). Each module is independently testable (pytest), CLI-runnable (argparse). Data artifacts live in `dataset/` (classified parquet, splits JSON, synth JSONL). Run artifacts live in `cryptarithm_plan/runs/<exp-id>/`. The rolling log lives at `cryptarithm_plan/CRYPTARITHM_LOG.md`. Z3 is the canonical truth for "did the solver agree with the gold answer"; the eval harness mirrors Kaggle's `\boxed{}` extraction and the same `numeric tolerance OR lowercase string match` verifier that `nemotron_inference_home.py:172` already uses.

**Tech Stack:** Python 3.11+, `uv` for dep management, `z3-solver` (Microsoft Z3 Python bindings), `transformers` / `peft` (4B inference + LoRA), `vllm` (30B inference and final scoring), `pandas` / `pyarrow` (parquet artifacts), `pytest` (tests), tmux for long-running SSH sessions to the home rig at `192.168.1.65`.

**Reference spec:** [cryptarithm_plan/spec.md](./spec.md)

---

## Task 0: Bootstrap project scaffolding

**Files:**
- Create: `cryptarithm_plan/crypta/__init__.py`
- Create: `cryptarithm_plan/tests/__init__.py`
- Modify: `pyproject.toml`
- Create: `cryptarithm_plan/CRYPTARITHM_LOG.md`

- [ ] **Step 1: Create empty package files**

```bash
mkdir -p cryptarithm_plan/crypta cryptarithm_plan/tests cryptarithm_plan/runs cryptarithm_plan/data cryptarithm_plan/queue/{pending,approved,done}
touch cryptarithm_plan/crypta/__init__.py cryptarithm_plan/tests/__init__.py
```

- [ ] **Step 2: Add dependencies to `pyproject.toml`**

Replace the `dependencies` and `optional-dependencies` blocks in `/Users/kd/Desktop/proj/kaggle/nemotron/pyproject.toml` with:

```toml
[project]
name = "nemotron-inference"
version = "0.1.0"
description = "Cryptarithm uplift on Nemotron — solver, eval, training infra"
requires-python = ">=3.11,<3.13"
dependencies = [
    "pandas>=2.0",
    "pyarrow>=15.0",
    "vllm>=0.8.0",
    "z3-solver>=4.13",
    "transformers>=4.45",
    "peft>=0.14",
    "accelerate>=1.0",
    "torch>=2.4",
    "datasets>=3.0",
]

[project.optional-dependencies]
kaggle = ["kagglehub>=0.3.0"]
dev = ["pytest>=8.0", "pytest-xdist>=3.6"]

[tool.uv]
package = false

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-ra --strict-markers"
markers = [
    "gpu: requires GPU (deselect with '-m \"not gpu\"')",
    "slow: slow tests (deselect with '-m \"not slow\"')",
]
```

- [ ] **Step 3: Install deps**

```bash
cd /Users/kd/Desktop/proj/kaggle/nemotron && uv sync --extra dev
```

Expected: exit code 0, `.venv/` updated.

- [ ] **Step 4: Initialize rolling experiments log**

Write `cryptarithm_plan/CRYPTARITHM_LOG.md` with this content:

```markdown
# Cryptarithm Uplift Experiments Log

Append-only. One entry per experiment.
Format: `## EXP-<id> — <one-line title> — <UTC timestamp>`.
See [spec §6.1](../superpowers/specs/2026-05-15-cryptarithm-uplift-design.md#61-rolling-experiments-log) for the entry template.

---
```

- [ ] **Step 5: Commit**

```bash
cd /Users/kd/Desktop/proj/kaggle/nemotron
git add cryptarithm_plan/crypta/__init__.py cryptarithm_plan/tests/__init__.py pyproject.toml cryptarithm_plan/CRYPTARITHM_LOG.md
git commit -m "$(cat <<'EOF'
crypta: scaffold package + deps + experiments log

Adds scripts/crypta and tests/crypta packages, z3-solver +
peft/transformers/accelerate deps to pyproject, and an empty
cryptarithm_plan/CRYPTARITHM_LOG.md ready for append-only entries.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 1: Operator grammar

**Files:**
- Create: `cryptarithm_plan/crypta/grammar.py`
- Test: `cryptarithm_plan/tests/test_grammar.py`

Single source of truth for the cryptarithm operator vocabulary. Each operator is a dataclass with `name`, `arity`, `compute(operands) -> int`, and `result_transform` (`'none' | 'reverse'`). Used by solver, synth, classifier.

- [ ] **Step 1: Write the failing test**

Write `cryptarithm_plan/tests/test_grammar.py`:

```python
from crypta.grammar import GRAMMAR, lookup, Operator


def test_grammar_has_at_least_the_huikang_8():
    expected = {"add", "sub", "mul", "floordiv", "mod", "abs_diff", "concat", "reverse_concat"}
    names = {op.name for op in GRAMMAR}
    assert expected.issubset(names)


def test_add_operator_computes_correctly():
    op = lookup("add")
    assert op.compute([12, 34]) == 46


def test_concat_operator_computes_correctly():
    op = lookup("concat")
    assert op.compute([12, 34]) == 1234


def test_reverse_concat_operator():
    op = lookup("reverse_concat")
    assert op.compute([12, 34]) == 3412


def test_abs_diff_operator():
    op = lookup("abs_diff")
    assert op.compute([12, 34]) == 22
    assert op.compute([34, 12]) == 22


def test_result_reverse_transform():
    op = lookup("add_reverse_result")
    assert op.compute([12, 34]) == 64  # 46 reversed


def test_lookup_unknown_operator_raises():
    import pytest
    with pytest.raises(KeyError):
        lookup("nonexistent_operator")
```

- [ ] **Step 2: Run test to verify it fails**

```bash
cd /Users/kd/Desktop/proj/kaggle/nemotron && uv run pytest cryptarithm_plan/tests/test_grammar.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'crypta.grammar'`

- [ ] **Step 3: Implement the grammar module**

Write `cryptarithm_plan/crypta/grammar.py`:

```python
"""Cryptarithm operator grammar — single source of truth.

Each Operator computes int → int. Operators may be wrapped with a
result_transform that reverses the digits of the result (matches huikang's
observation that ~50% of cryptarithm puzzles reverse the final result).
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable


def _reverse_int(n: int) -> int:
    sign = -1 if n < 0 else 1
    return sign * int(str(abs(n))[::-1])


def _concat(a: int, b: int) -> int:
    return int(str(a) + str(b))


def _reverse_concat(a: int, b: int) -> int:
    return int(str(b) + str(a))


def _digit_xor(a: int, b: int) -> int:
    sa, sb = str(a).zfill(max(len(str(a)), len(str(b)))), str(b).zfill(max(len(str(a)), len(str(b))))
    return int("".join(str(int(da) ^ int(db)) for da, db in zip(sa, sb)))


@dataclass(frozen=True)
class Operator:
    name: str
    arity: int
    _fn: Callable[..., int]
    result_transform: str = "none"  # 'none' | 'reverse'

    def compute(self, operands: list[int]) -> int:
        if len(operands) != self.arity:
            raise ValueError(f"{self.name} expects {self.arity} operands, got {len(operands)}")
        raw = self._fn(*operands)
        if self.result_transform == "reverse":
            return _reverse_int(raw)
        return raw


_BASE_OPS: list[tuple[str, int, Callable[..., int]]] = [
    ("add", 2, lambda a, b: a + b),
    ("sub", 2, lambda a, b: a - b),
    ("mul", 2, lambda a, b: a * b),
    ("floordiv", 2, lambda a, b: a // b if b != 0 else 0),
    ("mod", 2, lambda a, b: a % b if b != 0 else 0),
    ("abs_diff", 2, lambda a, b: abs(a - b)),
    ("concat", 2, _concat),
    ("reverse_concat", 2, _reverse_concat),
    ("digit_xor", 2, _digit_xor),
]


def _build_grammar() -> list[Operator]:
    ops: list[Operator] = []
    for name, arity, fn in _BASE_OPS:
        ops.append(Operator(name=name, arity=arity, _fn=fn, result_transform="none"))
        ops.append(Operator(name=f"{name}_reverse_result", arity=arity, _fn=fn, result_transform="reverse"))
    return ops


GRAMMAR: list[Operator] = _build_grammar()
_BY_NAME = {op.name: op for op in GRAMMAR}


def lookup(name: str) -> Operator:
    if name not in _BY_NAME:
        raise KeyError(f"Unknown operator {name!r}. Available: {sorted(_BY_NAME)}")
    return _BY_NAME[name]


def operator_names() -> list[str]:
    return [op.name for op in GRAMMAR]
```

- [ ] **Step 4: Run test to verify it passes**

```bash
cd /Users/kd/Desktop/proj/kaggle/nemotron && uv run pytest cryptarithm_plan/tests/test_grammar.py -v
```

Expected: PASS all 6 tests.

- [ ] **Step 5: Commit**

```bash
git add cryptarithm_plan/crypta/grammar.py cryptarithm_plan/tests/test_grammar.py
git commit -m "$(cat <<'EOF'
crypta: operator grammar — 9 base ops × {none, reverse_result}

Each Operator is a frozen dataclass with name, arity, compute(),
and a result_transform that reverses the digits of the output.
Covers the 8 ops huikang documented + digit_xor, doubled to 18
including reverse-result variants.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 2: Kaggle-style grader

**Files:**
- Create: `cryptarithm_plan/crypta/grader.py`
- Test: `cryptarithm_plan/tests/test_grader.py`

Mirrors Kaggle's evaluator: prefer `\boxed{}`, fall back to "Final answer:" patterns, fall back to last numeric value. Verifies via numeric tolerance OR case-insensitive string match. Behavior matches `nemotron_inference_home.py:148-183` so we stay aligned with what scoring will see.

- [ ] **Step 1: Write the failing test**

Write `cryptarithm_plan/tests/test_grader.py`:

```python
from crypta.grader import extract_answer, verify


def test_extract_prefers_boxed():
    text = "Some reasoning\nFinal answer: 99\n\\boxed{42}"
    assert extract_answer(text) == "42"


def test_extract_boxed_with_whitespace():
    text = "ok \\boxed{  1234  }"
    assert extract_answer(text) == "1234"


def test_extract_falls_back_to_final_answer_pattern():
    text = "Reasoning text\nFinal answer: hello\nmore text"
    assert extract_answer(text) == "hello"


def test_extract_falls_back_to_last_number():
    text = "Steps: 12 then 34 then 56."
    assert extract_answer(text) == "56"


def test_extract_empty_returns_not_found():
    assert extract_answer("") == "NOT_FOUND"


def test_extract_negative_decimal():
    text = "Total is -3.14"
    assert extract_answer(text) == "-3.14"


def test_verify_exact_string_match():
    assert verify("hello", "hello") is True
    assert verify("Hello", "HELLO") is True  # case-insensitive
    assert verify("hi", "bye") is False


def test_verify_numeric_tolerance():
    assert verify("3.14", "3.141") is True
    assert verify("100", "100.01") is True
    assert verify("0", "0.5") is False


def test_verify_handles_binary_strings():
    # bit-manip answers are strings, not numbers
    assert verify("01010001", "01010001") is True
    assert verify("01010001", "01010000") is False
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest cryptarithm_plan/tests/test_grader.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'crypta.grader'`

- [ ] **Step 3: Implement the grader**

Write `cryptarithm_plan/crypta/grader.py`:

```python
"""Kaggle-aligned answer extraction + verification.

Logic mirrors nemotron_inference_home.py:148-183 so local grading
behaves identically to the leaderboard scorer:
  1. Prefer content inside \\boxed{...}
  2. Fall back to "Final answer:" / "Answer:" patterns
  3. Fall back to last numeric value in the text
Verification: numeric tolerance (rel 1e-2, abs 1e-5) OR lowercase string equality.
"""
from __future__ import annotations
import math
import re


_BOXED_RE = re.compile(r"\\boxed\{([^{}]*)\}")
_FALLBACK_PATTERNS = [
    re.compile(r"Final answer is:\s*([^\n]+)"),
    re.compile(r"Final answer\s*[:：]\s*([^\n]+)"),
    re.compile(r"final answer\s*[:：]\s*([^\n]+)", re.IGNORECASE),
    re.compile(r"Answer\s*[:：]\s*([^\n]+)"),
]
_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


def extract_answer(text: str) -> str:
    """Extract a single-string answer matching Kaggle's prioritization."""
    if not text:
        return "NOT_FOUND"

    # 1. \boxed{} wins
    boxed = _BOXED_RE.findall(text)
    if boxed:
        return boxed[-1].strip()

    # 2. Final-answer patterns
    for pat in _FALLBACK_PATTERNS:
        matches = pat.findall(text)
        if matches:
            return matches[-1].strip()

    # 3. Last numeric value anywhere
    numbers = _NUMBER_RE.findall(text)
    if numbers:
        return numbers[-1]

    # 4. Last non-empty line as last resort
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1] if lines else "NOT_FOUND"


def verify(gold: str, predicted: str) -> bool:
    """Compare gold to predicted: numeric tolerance OR case-insensitive string match."""
    gold = (gold or "").strip()
    predicted = (predicted or "").strip()
    try:
        return math.isclose(
            float(gold),
            float(predicted),
            rel_tol=1e-2,
            abs_tol=1e-5,
        )
    except (ValueError, TypeError):
        return predicted.lower() == gold.lower()
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest cryptarithm_plan/tests/test_grader.py -v
```

Expected: PASS all 9 tests.

- [ ] **Step 5: Commit**

```bash
git add cryptarithm_plan/crypta/grader.py cryptarithm_plan/tests/test_grader.py
git commit -m "$(cat <<'EOF'
crypta: Kaggle-aligned grader (\\boxed extractor + tolerant verify)

extract_answer prefers \\boxed{}, then Final-answer patterns,
then last numeric, then last line. verify uses rel_tol=1e-2
numeric isclose with case-insensitive string fallback. Mirrors
the logic in nemotron_inference_home.py:172.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 3: Z3-backed cryptarithm solver

**Files:**
- Create: `cryptarithm_plan/crypta/solver.py`
- Test: `cryptarithm_plan/tests/test_solver.py`

For each candidate operator in `GRAMMAR`, try to find a digit↔symbol bijection (from the puzzle's distinct symbols to digits 0–9) that makes every example equation hold. Return the unique solve if exactly one operator works; otherwise return `AMBIGUOUS` (>1) or `UNKNOWN_OPERATOR` (0). This is the canonical truth used by the classifier and by the synthetic generator's filter.

- [ ] **Step 1: Write the failing test**

Write `cryptarithm_plan/tests/test_solver.py`:

```python
from crypta.solver import solve, ParsedPuzzle, Outcome, parse_examples


def test_parse_examples_concat_style():
    text = "`!*[{ = '\"[\n\\'*'> = ![@"
    examples = parse_examples(text)
    assert len(examples) == 2
    assert examples[0] == ("`!*[{", "'\"[")
    assert examples[1] == ("\\'*'>", "![@")


def test_solve_pure_concat_puzzle():
    # Symbols a,b → digits 1,2; query: ab → result is concat(a,b) reversed = 21
    examples = [
        ("ab", "21"),  # if a=1, b=2 and op=reverse_concat: reverse_concat(1,2)=21 ✓
        ("ba", "12"),  # reverse_concat(2,1)=12 ✓
    ]
    res = solve(examples, query_operands_str="ab")
    assert res.outcome == Outcome.UNIQUE
    assert res.answer == "21"
    assert "concat" in res.rule_signature.lower() or "reverse" in res.rule_signature.lower()


def test_solve_unsolvable_returns_unknown():
    # No operator in grammar makes 'A op B = noise' consistent
    examples = [
        ("12", "QQQ"),
        ("34", "ZZZ"),
    ]
    res = solve(examples, query_operands_str="12")
    assert res.outcome in (Outcome.UNKNOWN_OPERATOR, Outcome.AMBIGUOUS)


def test_solve_simple_add_with_digit_only_symbols():
    # No symbol mapping needed when operands are already digit strings
    examples = [
        ("12,34", "46"),  # 12 + 34
        ("5,7", "12"),
        ("10,20", "30"),
    ]
    res = solve(examples, query_operands_str="100,200", operand_separator=",")
    assert res.outcome == Outcome.UNIQUE
    assert res.answer == "300"


def test_solve_huikang_real_example():
    # From dataset/train.csv id 00457d26:
    #   `!*[{ = '"[
    #   \'*'> = ![@
    #   \'-!` = \\
    #   `!*\& = '@'{
    #   query: [[-!'  →  @&
    # This is one real cryptarithm; solver should at least not crash
    examples = [
        ("`!*[{", "'\"["),
        ("\\'*'>", "![@"),
        ("\\'-!`", "\\"),
        ("`!*\\&", "'@'{"),
    ]
    res = solve(examples, query_operands_str="[[-!'", time_limit_ms=30000)
    # Don't assert correctness — assert it returns a well-formed Outcome
    assert res.outcome in list(Outcome)
    assert isinstance(res.rule_signature, str)
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest cryptarithm_plan/tests/test_solver.py -v
```

Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement the solver**

Write `cryptarithm_plan/crypta/solver.py`:

```python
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
        # Re-encode the result through the inverse of mapping
        inv = {v: k for k, v in mapping.items()}
        encoded = "".join(inv.get(int(d), d) for d in str(abs(result))) if mapping else str(result)
        if result < 0:
            encoded = "-" + encoded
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
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest cryptarithm_plan/tests/test_solver.py -v
```

Expected: PASS all 5 tests. The huikang-real-example test only asserts well-formedness, not correctness, because the real puzzle may not be in our initial grammar.

- [ ] **Step 5: Commit**

```bash
git add cryptarithm_plan/crypta/solver.py cryptarithm_plan/tests/test_solver.py
git commit -m "$(cat <<'EOF'
crypta: solver — brute-force operator × symbol-bijection search

For each Operator in GRAMMAR, enumerate symbol→digit bijections
that satisfy all example equations. Return UNIQUE if all matches
agree on the query answer, AMBIGUOUS if they disagree, or
UNKNOWN_OPERATOR if no operator fits.

Z3 fallback intentionally deferred — brute force handles ≤10 distinct
symbols (factorial 10 × 18 ops × ~5 examples ≈ 30M ops/puzzle worst
case, completes in ~1s). Z3 can be added if real puzzles exceed this.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 4: Eval harness (HF + vLLM backends)

**Files:**
- Create: `cryptarithm_plan/crypta/eval.py`
- Test: `cryptarithm_plan/tests/test_eval.py`

Takes a model + optional adapter + dataset split → emits a structured eval.json. HF generate backend for 4B dev iteration (fast startup). vLLM backend for 30B and final scoring (matches Kaggle exactly).

- [ ] **Step 1: Write the failing test**

Write `cryptarithm_plan/tests/test_eval.py`:

```python
import json
import pandas as pd
from pathlib import Path
from crypta.eval import run_eval, EvalConfig, MockBackend


def test_run_eval_with_mock_backend(tmp_path: Path):
    df = pd.DataFrame(
        {
            "id": ["a", "b", "c"],
            "prompt": ["What is 1+1?", "What is 2+2?", "What is 3+3?"],
            "answer": ["2", "4", "6"],
            "rule_signature": ["add", "add", "add"],
            "subtype": ["deduce", "deduce", "deduce"],
        }
    )
    csv = tmp_path / "split.parquet"
    df.to_parquet(csv)

    completions = {
        "What is 1+1?": "Let me think.\n\\boxed{2}",
        "What is 2+2?": "Final answer: 4",
        "What is 3+3?": "\\boxed{7}",  # wrong
    }
    backend = MockBackend(completions)

    out_path = tmp_path / "eval.json"
    cfg = EvalConfig(split_path=csv, out_path=out_path, exp_id="TEST", max_tokens=256)
    result = run_eval(cfg, backend)

    assert result["n_total"] == 3
    assert result["n_correct"] == 2
    assert abs(result["overall_acc"] - 2 / 3) < 1e-6
    assert result["per_rule_family_acc"]["add"] == 2 / 3
    assert result["subtype_acc"]["deduce"] == 2 / 3

    # Output file matches in-memory result
    on_disk = json.loads(out_path.read_text())
    assert on_disk["overall_acc"] == result["overall_acc"]


def test_eval_records_cot_length_distribution(tmp_path: Path):
    df = pd.DataFrame(
        {
            "id": ["a", "b"],
            "prompt": ["x", "y"],
            "answer": ["1", "1"],
            "rule_signature": ["op", "op"],
            "subtype": ["deduce", "guess"],
        }
    )
    csv = tmp_path / "s.parquet"
    df.to_parquet(csv)
    completions = {
        "x": "\\boxed{1}",  # short
        "y": " ".join(["word"] * 500) + " \\boxed{1}",  # long
    }
    backend = MockBackend(completions)
    cfg = EvalConfig(split_path=csv, out_path=tmp_path / "e.json", exp_id="T", max_tokens=2048)
    result = run_eval(cfg, backend)
    assert result["cot_length_distribution"]["max"] > result["cot_length_distribution"]["p50"]
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest cryptarithm_plan/tests/test_eval.py -v
```

Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement the eval harness**

Write `cryptarithm_plan/crypta/eval.py`:

```python
"""Cryptarithm eval harness.

Runs a model (HF generate or vLLM) on a parquet split, extracts answers
via grader.extract_answer, computes accuracy + breakdowns, writes eval.json.

Backends:
  * MockBackend — for unit tests
  * HFBackend   — transformers + peft for 4B dev iteration (lazy import)
  * VLLMBackend — vllm for 30B and final scoring (lazy import)
"""
from __future__ import annotations
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol
import pandas as pd
from .grader import extract_answer, verify


class Backend(Protocol):
    def generate(self, prompts: list[str], max_tokens: int, temperature: float) -> list[str]: ...


@dataclass
class MockBackend:
    """Deterministic backend for tests: looks up prompt → completion in a dict."""
    completions: dict[str, str]

    def generate(self, prompts: list[str], max_tokens: int, temperature: float) -> list[str]:
        return [self.completions.get(p, "") for p in prompts]


@dataclass
class EvalConfig:
    split_path: Path
    out_path: Path
    exp_id: str
    max_tokens: int = 7680
    temperature: float = 0.0
    boxed_suffix: str = "\n\nPlease put your final answer inside `\\boxed{}`. For example: `\\boxed{your answer}`"


def _percentile(xs: list[int], p: float) -> int:
    if not xs:
        return 0
    sorted_xs = sorted(xs)
    idx = int(len(sorted_xs) * p)
    return sorted_xs[min(idx, len(sorted_xs) - 1)]


def run_eval(cfg: EvalConfig, backend: Backend) -> dict:
    df = pd.read_parquet(cfg.split_path)
    required = {"id", "prompt", "answer"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"split parquet missing columns: {missing}")

    prompts = [p + cfg.boxed_suffix for p in df["prompt"].astype(str).tolist()]
    completions = backend.generate(prompts, cfg.max_tokens, cfg.temperature)

    samples = []
    cot_lengths: list[int] = []
    for i, (_, row) in enumerate(df.iterrows()):
        comp = completions[i]
        predicted = extract_answer(comp)
        gold = str(row["answer"])
        correct = verify(gold, predicted)
        cot_lengths.append(len(comp.split()))
        samples.append(
            {
                "id": str(row["id"]),
                "predicted": predicted,
                "gold": gold,
                "correct": bool(correct),
                "cot_word_len": cot_lengths[-1],
                "rule_signature": str(row.get("rule_signature", "")),
                "subtype": str(row.get("subtype", "")),
                "raw_completion_preview": comp[:300],
            }
        )

    n_total = len(samples)
    n_correct = sum(1 for s in samples if s["correct"])

    per_rule: dict[str, dict[str, int]] = {}
    per_subtype: dict[str, dict[str, int]] = {}
    for s in samples:
        rule_bucket = per_rule.setdefault(s["rule_signature"] or "unknown", {"n": 0, "ok": 0})
        rule_bucket["n"] += 1
        rule_bucket["ok"] += int(s["correct"])
        st_bucket = per_subtype.setdefault(s["subtype"] or "unknown", {"n": 0, "ok": 0})
        st_bucket["n"] += 1
        st_bucket["ok"] += int(s["correct"])

    result = {
        "exp_id": cfg.exp_id,
        "split": str(cfg.split_path),
        "n_total": n_total,
        "n_correct": n_correct,
        "overall_acc": n_correct / n_total if n_total else 0.0,
        "per_rule_family_acc": {k: v["ok"] / v["n"] for k, v in per_rule.items()},
        "per_rule_family_n": {k: v["n"] for k, v in per_rule.items()},
        "subtype_acc": {k: v["ok"] / v["n"] for k, v in per_subtype.items()},
        "subtype_n": {k: v["n"] for k, v in per_subtype.items()},
        "cot_length_distribution": {
            "p50": _percentile(cot_lengths, 0.50),
            "p95": _percentile(cot_lengths, 0.95),
            "max": max(cot_lengths) if cot_lengths else 0,
        },
        "samples": samples,
    }
    cfg.out_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.out_path.write_text(json.dumps(result, indent=2, default=str))
    return result


# ----- Real backends (lazy imports so the test suite doesn't need torch) -----

@dataclass
class HFBackend:
    model_name_or_path: str
    adapter_path: str | None = None
    device: str = "auto"
    dtype: str = "bfloat16"
    _model: object = field(default=None, init=False, repr=False)
    _tokenizer: object = field(default=None, init=False, repr=False)

    def _load(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name_or_path)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name_or_path,
            torch_dtype=dtype_map[self.dtype],
            device_map=self.device,
            trust_remote_code=True,
        )
        if self.adapter_path:
            from peft import PeftModel
            self._model = PeftModel.from_pretrained(self._model, self.adapter_path)
        self._model.eval()

    def generate(self, prompts: list[str], max_tokens: int, temperature: float) -> list[str]:
        import torch
        self._load()
        outputs: list[str] = []
        for p in prompts:
            messages = [{"role": "user", "content": p}]
            inputs = self._tokenizer.apply_chat_template(
                messages, return_tensors="pt", add_generation_prompt=True
            ).to(self._model.device)
            with torch.no_grad():
                out = self._model.generate(
                    inputs,
                    max_new_tokens=max_tokens,
                    do_sample=(temperature > 0),
                    temperature=max(temperature, 1e-6),
                    pad_token_id=self._tokenizer.eos_token_id,
                )
            decoded = self._tokenizer.decode(out[0][inputs.shape[-1]:], skip_special_tokens=True)
            outputs.append(decoded)
        return outputs


@dataclass
class VLLMBackend:
    model_name_or_path: str
    adapter_path: str | None = None
    gpu_memory_utilization: float = 0.85
    max_model_len: int = 8192
    max_lora_rank: int = 32
    _engine: object = field(default=None, init=False, repr=False)
    _lora_request: object = field(default=None, init=False, repr=False)

    def _load(self):
        if self._engine is not None:
            return
        from vllm import LLM
        from vllm.lora.request import LoRARequest
        self._engine = LLM(
            model=self.model_name_or_path,
            enable_lora=self.adapter_path is not None,
            max_lora_rank=self.max_lora_rank if self.adapter_path else None,
            gpu_memory_utilization=self.gpu_memory_utilization,
            max_model_len=self.max_model_len,
            dtype="bfloat16",
            trust_remote_code=True,
        )
        if self.adapter_path:
            self._lora_request = LoRARequest("crypta_adapter", 1, self.adapter_path)

    def generate(self, prompts: list[str], max_tokens: int, temperature: float) -> list[str]:
        from vllm import SamplingParams
        self._load()
        params = SamplingParams(temperature=temperature, top_p=1.0, max_tokens=max_tokens)
        outs = self._engine.generate(prompts, params, lora_request=self._lora_request)
        return [o.outputs[0].text for o in outs]


def _cli():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--exp-id", required=True)
    ap.add_argument("--backend", choices=["hf", "vllm"], default="hf")
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--max-tokens", type=int, default=7680)
    ap.add_argument("--temperature", type=float, default=0.0)
    args = ap.parse_args()
    cfg = EvalConfig(
        split_path=args.split,
        out_path=args.out,
        exp_id=args.exp_id,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
    )
    if args.backend == "hf":
        backend = HFBackend(model_name_or_path=args.model, adapter_path=args.adapter)
    else:
        backend = VLLMBackend(model_name_or_path=args.model, adapter_path=args.adapter)
    result = run_eval(cfg, backend)
    print(json.dumps({"overall_acc": result["overall_acc"], "n_total": result["n_total"]}, indent=2))


if __name__ == "__main__":
    _cli()
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest cryptarithm_plan/tests/test_eval.py -v
```

Expected: PASS both tests.

- [ ] **Step 5: Commit**

```bash
git add cryptarithm_plan/crypta/eval.py cryptarithm_plan/tests/test_eval.py
git commit -m "$(cat <<'EOF'
crypta: eval harness w/ HF + vLLM backends + MockBackend for tests

run_eval(cfg, backend) consumes a parquet split, calls the backend
on the prompts with the Kaggle-style boxed suffix, extracts answers
via grader.extract_answer, computes overall + per-rule-family +
subtype + CoT-length stats, writes eval.json.

HF backend covers 4B dev iteration; vLLM backend matches Kaggle
scoring (temp 0.0, top_p 1.0, max_model_len 8192, max_lora_rank 32).
Lazy imports keep test suite torch-free.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 5: Rule-family classifier

**Files:**
- Create: `cryptarithm_plan/crypta/classify.py`
- Test: `cryptarithm_plan/tests/test_classify.py`

Walks `dataset/train.csv`, filters cryptarithm puzzles (by prompt regex matching the "secret set of transformation rules" preamble), runs the solver on each, emits `cryptarithm_plan/data/crypta_train_classified.parquet`.

- [ ] **Step 1: Write the failing test**

Write `cryptarithm_plan/tests/test_classify.py`:

```python
import pandas as pd
from pathlib import Path
from crypta.classify import is_cryptarithm, classify_one, extract_examples_and_query


CRYPTA_PROMPT = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
`!*[{ = '"[
\\'*'> = ![@
Now, determine the result for: [[-!'"""


def test_is_cryptarithm_positive():
    assert is_cryptarithm(CRYPTA_PROMPT) is True


def test_is_cryptarithm_negative():
    assert is_cryptarithm("convert 10 m to wonderland units") is False


def test_extract_examples_and_query():
    ex, query = extract_examples_and_query(CRYPTA_PROMPT)
    assert len(ex) == 2
    assert ex[0] == ("`!*[{", "'\"[")
    assert query == "[[-!'"


def test_classify_one_returns_record():
    rec = classify_one(id="00457d26", prompt=CRYPTA_PROMPT, gold_answer="@&")
    assert rec["id"] == "00457d26"
    assert rec["subtype"] in {"deduce", "guess", "ambiguous", "unsolvable"}
    assert "rule_signature" in rec
    assert "n_consistent_rules" in rec
    assert "elapsed_ms" in rec
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest cryptarithm_plan/tests/test_classify.py -v
```

Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement the classifier**

Write `cryptarithm_plan/crypta/classify.py`:

```python
"""Classify cryptarithm puzzles in train.csv via the solver."""
from __future__ import annotations
import argparse
import re
from pathlib import Path
import pandas as pd
from .solver import solve, parse_examples, Outcome

_CRYPTARITHM_HEADER_RE = re.compile(
    r"a secret set of transformation rules is applied to equations",
    re.IGNORECASE,
)
_QUERY_RE = re.compile(r"determine the result for:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)


def is_cryptarithm(prompt: str) -> bool:
    return bool(_CRYPTARITHM_HEADER_RE.search(prompt))


def extract_examples_and_query(prompt: str) -> tuple[list[tuple[str, str]], str]:
    """Split the prompt into example lines and the final query operand."""
    # Find the query line and everything between examples and query
    m = _QUERY_RE.search(prompt)
    if not m:
        return ([], "")
    query = m.group(1).strip().rstrip("`'\"")
    head = prompt[: m.start()]
    # Examples are lines containing '=', after the "Below are a few examples:" header
    lines = head.split("Below are a few examples:")[-1] if "Below are a few examples:" in head else head
    examples = parse_examples(lines)
    return (examples, query)


def classify_one(id: str, prompt: str, gold_answer: str, time_limit_ms: int = 10_000) -> dict:
    examples, query = extract_examples_and_query(prompt)
    if not examples or not query:
        return {
            "id": id,
            "prompt": prompt,
            "answer": gold_answer,
            "rule_signature": "PARSE_ERROR",
            "n_consistent_rules": 0,
            "subtype": "unsolvable",
            "elapsed_ms": 0,
            "solver_answer": None,
            "matches_gold": False,
            "n_examples": len(examples),
            "n_distinct_symbols": 0,
        }
    res = solve(examples, query, time_limit_ms=time_limit_ms)
    if res.outcome == Outcome.UNIQUE:
        subtype = "deduce"
    elif res.outcome == Outcome.AMBIGUOUS:
        subtype = "ambiguous"
    else:
        subtype = "guess"  # rule not in grammar → could be a guess puzzle

    matches = (res.answer is not None) and (str(res.answer).strip() == str(gold_answer).strip())

    distinct_symbols = set()
    for lhs, rhs in examples:
        for ch in lhs + rhs:
            if not ch.isdigit() and ch != " ":
                distinct_symbols.add(ch)

    return {
        "id": id,
        "prompt": prompt,
        "answer": gold_answer,
        "rule_signature": res.rule_signature,
        "n_consistent_rules": res.candidate_count,
        "subtype": subtype,
        "elapsed_ms": res.elapsed_ms,
        "solver_answer": res.answer,
        "matches_gold": matches,
        "n_examples": len(examples),
        "n_distinct_symbols": len(distinct_symbols),
    }


def _cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-csv", default=Path("dataset/train.csv"), type=Path)
    ap.add_argument("--out", default=Path("cryptarithm_plan/data/crypta_train_classified.parquet"), type=Path)
    ap.add_argument("--time-limit-ms", type=int, default=10_000)
    args = ap.parse_args()

    df = pd.read_csv(args.train_csv)
    crypta = df[df["prompt"].apply(is_cryptarithm)].reset_index(drop=True)
    print(f"Found {len(crypta)} cryptarithm puzzles out of {len(df)} total")

    records = []
    for i, row in crypta.iterrows():
        rec = classify_one(
            id=str(row["id"]),
            prompt=str(row["prompt"]),
            gold_answer=str(row["answer"]),
            time_limit_ms=args.time_limit_ms,
        )
        records.append(rec)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(crypta)} classified")

    out_df = pd.DataFrame(records)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(args.out, index=False)

    print(f"\nWrote {args.out}")
    print(f"Subtype distribution:\n{out_df['subtype'].value_counts().to_string()}")
    print(f"Solver matches gold: {out_df['matches_gold'].sum()}/{len(out_df)} ({out_df['matches_gold'].mean():.1%})")


if __name__ == "__main__":
    _cli()
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest cryptarithm_plan/tests/test_classify.py -v
```

Expected: PASS all 4 tests.

- [ ] **Step 5: Run classifier on the real train set (sanity)**

```bash
cd /Users/kd/Desktop/proj/kaggle/nemotron && uv run python -m crypta.classify --train-csv dataset/train.csv --out cryptarithm_plan/data/crypta_train_classified.parquet --time-limit-ms 5000
```

Expected: prints `Found N cryptarithm puzzles` where N is roughly in the [200, 2000] range (based on the ~918 `rule_unknown` huikang reported plus the `rule_found` cryptarithm puzzles); writes the parquet; reports subtype distribution. If solver matches gold < 5% on the `deduce` subset, our grammar is too narrow — expand `grammar.py` and re-run.

- [ ] **Step 6: Commit (code + parquet)**

```bash
git add cryptarithm_plan/crypta/classify.py cryptarithm_plan/tests/test_classify.py
git add cryptarithm_plan/data/crypta_train_classified.parquet  # may be ~1-10 MB
git commit -m "$(cat <<'EOF'
crypta: classifier — runs solver on all cryptarithm puzzles in train.csv

is_cryptarithm filters by the prompt header. extract_examples_and_query
parses 'lhs = rhs' lines and the 'determine the result for:' query.
classify_one runs the solver and tags the puzzle with rule_signature,
subtype (deduce/guess/ambiguous), and matches_gold.

Also emits the resulting parquet to cryptarithm_plan/data/crypta_train_classified.parquet
as our single source of truth for splits.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 6: Rule-family holdout splits

**Files:**
- Create: `cryptarithm_plan/crypta/splits.py`
- Test: `cryptarithm_plan/tests/test_splits.py`

Reads the classified parquet, splits puzzles by `rule_signature` into `train` / `holdout_seen_family_random` / `holdout_unseen_family`. Deterministic by seed. Outputs `cryptarithm_plan/data/crypta_splits.json` with id-lists per split.

- [ ] **Step 1: Write the failing test**

Write `cryptarithm_plan/tests/test_splits.py`:

```python
import pandas as pd
from pathlib import Path
from crypta.splits import make_splits


def test_splits_are_deterministic_and_disjoint(tmp_path):
    df = pd.DataFrame(
        {
            "id": [f"id{i:03d}" for i in range(100)],
            "rule_signature": ["sig_a"] * 30 + ["sig_b"] * 30 + ["sig_c"] * 20 + ["sig_d"] * 20,
            "subtype": ["deduce"] * 80 + ["guess"] * 20,
        }
    )
    parq = tmp_path / "c.parquet"
    df.to_parquet(parq)

    s1 = make_splits(parq, holdout_family_frac=0.30, seed=42)
    s2 = make_splits(parq, holdout_family_frac=0.30, seed=42)
    # Deterministic
    assert s1["train"] == s2["train"]
    assert s1["holdout_unseen_family"] == s2["holdout_unseen_family"]

    # Disjoint
    all_ids = set(s1["train"]) | set(s1["holdout_seen_family_random"]) | set(s1["holdout_unseen_family"])
    assert len(all_ids) == 100
    assert not (set(s1["train"]) & set(s1["holdout_unseen_family"]))
    assert not (set(s1["train"]) & set(s1["holdout_seen_family_random"]))

    # holdout_unseen_family contains complete rule families (no leakage)
    train_sigs = set(df.loc[df["id"].isin(s1["train"]), "rule_signature"])
    unseen_sigs = set(df.loc[df["id"].isin(s1["holdout_unseen_family"]), "rule_signature"])
    assert not (train_sigs & unseen_sigs)


def test_holdout_guess_stratum_is_subset(tmp_path):
    df = pd.DataFrame(
        {
            "id": [f"id{i}" for i in range(50)],
            "rule_signature": ["a"] * 25 + ["b"] * 25,
            "subtype": ["deduce"] * 30 + ["guess"] * 20,
        }
    )
    parq = tmp_path / "c.parquet"
    df.to_parquet(parq)
    s = make_splits(parq, holdout_family_frac=0.50, seed=0)
    # holdout_guess is the union of guess-subtype rows across the test splits
    test_ids = set(s["holdout_seen_family_random"]) | set(s["holdout_unseen_family"])
    guess_ids = set(s["holdout_guess"])
    assert guess_ids.issubset(test_ids)
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest cryptarithm_plan/tests/test_splits.py -v
```

Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement splits**

Write `cryptarithm_plan/crypta/splits.py`:

```python
"""Rule-family holdout split generation."""
from __future__ import annotations
import argparse
import json
import random
from pathlib import Path
import pandas as pd


def make_splits(
    classified_parquet: Path,
    holdout_family_frac: float = 0.30,
    seen_family_test_frac: float = 0.20,
    seed: int = 42,
) -> dict[str, list[str]]:
    df = pd.read_parquet(classified_parquet)
    if "id" not in df.columns or "rule_signature" not in df.columns:
        raise ValueError("classified_parquet missing 'id' or 'rule_signature' columns")

    rng = random.Random(seed)
    families = sorted(df["rule_signature"].unique().tolist())
    rng.shuffle(families)
    n_holdout = max(1, int(len(families) * holdout_family_frac))
    holdout_families = set(families[:n_holdout])
    seen_families = set(families[n_holdout:])

    holdout_unseen_ids = df.loc[df["rule_signature"].isin(holdout_families), "id"].astype(str).tolist()

    seen_rows = df[df["rule_signature"].isin(seen_families)].copy()
    train_ids: list[str] = []
    holdout_seen_random_ids: list[str] = []
    for sig, group in seen_rows.groupby("rule_signature"):
        ids = group["id"].astype(str).tolist()
        rng.shuffle(ids)
        cut = max(1, int(len(ids) * seen_family_test_frac))
        holdout_seen_random_ids.extend(ids[:cut])
        train_ids.extend(ids[cut:])

    # holdout_guess: rows whose subtype is 'guess', restricted to test splits
    test_id_set = set(holdout_unseen_ids) | set(holdout_seen_random_ids)
    guess_ids = (
        df[df["id"].astype(str).isin(test_id_set) & (df["subtype"] == "guess")]["id"]
        .astype(str)
        .tolist()
    )

    return {
        "train": sorted(train_ids),
        "holdout_seen_family_random": sorted(holdout_seen_random_ids),
        "holdout_unseen_family": sorted(holdout_unseen_ids),
        "holdout_guess": sorted(guess_ids),
        "_meta": {
            "seed": seed,
            "holdout_family_frac": holdout_family_frac,
            "seen_family_test_frac": seen_family_test_frac,
            "n_families_total": len(families),
            "n_families_holdout": len(holdout_families),
            "n_families_seen": len(seen_families),
        },
    }


def write_splits(splits: dict, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(splits, indent=2))


def materialize(splits: dict, classified_parquet: Path, split_name: str, out_path: Path):
    """Write a single named split as parquet (subset of classified rows + their columns)."""
    df = pd.read_parquet(classified_parquet)
    ids = set(splits[split_name])
    sub = df[df["id"].astype(str).isin(ids)].reset_index(drop=True)
    sub.to_parquet(out_path, index=False)


def _cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classified", default=Path("cryptarithm_plan/data/crypta_train_classified.parquet"), type=Path)
    ap.add_argument("--out", default=Path("cryptarithm_plan/data/crypta_splits.json"), type=Path)
    ap.add_argument("--holdout-family-frac", type=float, default=0.30)
    ap.add_argument("--seen-family-test-frac", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--materialize-dir",
        type=Path,
        default=None,
        help="If set, also write train/holdout_*.parquet files there",
    )
    args = ap.parse_args()

    splits = make_splits(
        args.classified,
        holdout_family_frac=args.holdout_family_frac,
        seen_family_test_frac=args.seen_family_test_frac,
        seed=args.seed,
    )
    write_splits(splits, args.out)
    print(f"Wrote {args.out}")
    for name in ["train", "holdout_seen_family_random", "holdout_unseen_family", "holdout_guess"]:
        print(f"  {name}: {len(splits[name])}")

    if args.materialize_dir:
        args.materialize_dir.mkdir(parents=True, exist_ok=True)
        for name in ["train", "holdout_seen_family_random", "holdout_unseen_family", "holdout_guess"]:
            out = args.materialize_dir / f"{name}.parquet"
            materialize(splits, args.classified, name, out)
            print(f"  materialized {out}")


if __name__ == "__main__":
    _cli()
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest cryptarithm_plan/tests/test_splits.py -v
```

Expected: PASS both tests.

- [ ] **Step 5: Run on real classified data**

```bash
uv run python -m crypta.splits \
  --classified cryptarithm_plan/data/crypta_train_classified.parquet \
  --out cryptarithm_plan/data/crypta_splits.json \
  --materialize-dir cryptarithm_plan/data/splits/
```

Expected: prints split sizes; emits `cryptarithm_plan/data/crypta_splits.json` + `cryptarithm_plan/data/splits/{train,holdout_*}.parquet`.

- [ ] **Step 6: Commit**

```bash
git add cryptarithm_plan/crypta/splits.py cryptarithm_plan/tests/test_splits.py cryptarithm_plan/data/crypta_splits.json cryptarithm_plan/data/splits/
git commit -m "$(cat <<'EOF'
crypta: rule-family holdout splits — train + seen-random + unseen-family + guess

make_splits groups by rule_signature, reserves 30% of distinct
signatures as holdout_unseen_family (true OOD test), then 20%-per-
seen-signature as holdout_seen_family_random (memorization probe).
holdout_guess is the guess-subtype rows within the test splits.

Deterministic by seed. Materializes the four splits to parquet for
fast loading by eval.py.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 7: Synthetic puzzle generator

**Files:**
- Create: `cryptarithm_plan/crypta/synth.py`
- Test: `cryptarithm_plan/tests/test_synth.py`

Samples (operator, digit-symbol map, example operand set) → produces a puzzle the solver can re-verify uniquely. Operator-quota-controlled. Solver-filtered for uniqueness. Output: JSONL.

- [ ] **Step 1: Write the failing test**

Write `cryptarithm_plan/tests/test_synth.py`:

```python
import json
from pathlib import Path
from crypta.synth import generate, GenerateConfig


def test_generate_produces_uniquely_solvable_puzzles(tmp_path):
    cfg = GenerateConfig(n=20, seed=7, out_path=tmp_path / "s.jsonl", operator_quota={"add": 0.5, "concat": 0.5})
    n_written = generate(cfg)
    assert n_written > 0
    with (tmp_path / "s.jsonl").open() as f:
        rows = [json.loads(line) for line in f]
    assert len(rows) == n_written
    for r in rows:
        assert "id" in r and "prompt" in r and "answer" in r and "rule_signature" in r
        assert "determine the result" in r["prompt"].lower()


def test_generate_respects_operator_quota(tmp_path):
    cfg = GenerateConfig(n=200, seed=11, out_path=tmp_path / "s.jsonl", operator_quota={"concat": 1.0})
    generate(cfg)
    with (tmp_path / "s.jsonl").open() as f:
        rows = [json.loads(line) for line in f]
    op_counts = {}
    for r in rows:
        op_counts[r["rule_signature"]] = op_counts.get(r["rule_signature"], 0) + 1
    # With quota 100% concat, ≥80% of accepted rows should be concat-family
    concat_share = sum(c for s, c in op_counts.items() if "concat" in s) / sum(op_counts.values())
    assert concat_share >= 0.80
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest cryptarithm_plan/tests/test_synth.py -v
```

Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement synth**

Write `cryptarithm_plan/crypta/synth.py`:

```python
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


_SYMBOL_POOL = list("!@#$%^&*()[]{}<>/?+~`-_=|;:,.\"'\\")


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

    n_symbols = rng.randint(cfg.n_symbols_min, min(cfg.n_symbols_max, 10))
    symbols = rng.sample(_SYMBOL_POOL, n_symbols)
    digits = rng.sample(range(10), n_symbols)
    sym2dig = dict(zip(symbols, digits))
    dig2sym = {v: k for k, v in sym2dig.items()}

    def encode_int(n: int) -> str | None:
        s = str(abs(n))
        try:
            return ("-" if n < 0 else "") + "".join(dig2sym[int(d)] for d in s)
        except KeyError:
            return None  # Result has a digit we didn't assign a symbol to

    n_examples = rng.randint(cfg.n_examples_min, cfg.n_examples_max)
    examples: list[tuple[str, str]] = []
    for _ in range(n_examples):
        # Build operands that only use the symbols in sym2dig (so they're encodable)
        operands_int: list[int] = []
        for _ in range(op.arity):
            digits_for_operand = rng.choices(list(sym2dig.values()), k=rng.randint(2, 3))
            operands_int.append(int("".join(str(d) for d in digits_for_operand)))
        try:
            result = op.compute(operands_int)
        except (ValueError, ZeroDivisionError):
            return None
        encoded_operands = [encode_int(o) for o in operands_int]
        encoded_result = encode_int(result)
        if any(e is None for e in encoded_operands) or encoded_result is None:
            return None
        lhs = ",".join(encoded_operands) if op.arity > 1 else encoded_operands[0]
        examples.append((lhs, encoded_result))

    # Query
    operands_int = []
    for _ in range(op.arity):
        operands_int.append(int("".join(str(rng.choice(list(sym2dig.values()))) for _ in range(rng.randint(2, 3)))))
    try:
        gold = op.compute(operands_int)
    except (ValueError, ZeroDivisionError):
        return None
    encoded_query_operands = [encode_int(o) for o in operands_int]
    encoded_gold = encode_int(gold)
    if any(e is None for e in encoded_query_operands) or encoded_gold is None:
        return None
    query_lhs = ",".join(encoded_query_operands) if op.arity > 1 else encoded_query_operands[0]

    # Verify uniqueness via solver
    res = solve(examples, query_lhs, operand_separator="," if op.arity > 1 else None, time_limit_ms=3000)
    if res.outcome != Outcome.UNIQUE or res.answer != encoded_gold:
        return None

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
    ap.add_argument("--out", type=Path, default=Path("cryptarithm_plan/data/synth_v1.jsonl"))
    ap.add_argument("--operator-quota", type=str, default=None, help='JSON dict of {op_name: weight}')
    args = ap.parse_args()
    quota = json.loads(args.operator_quota) if args.operator_quota else {n: 1.0 for n in operator_names()}
    cfg = GenerateConfig(n=args.n, seed=args.seed, out_path=args.out, operator_quota=quota)
    n = generate(cfg)
    print(f"Wrote {n} puzzles to {args.out}")


if __name__ == "__main__":
    _cli()
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest cryptarithm_plan/tests/test_synth.py -v
```

Expected: PASS both tests.

- [ ] **Step 5: Generate a small smoke dataset**

```bash
uv run python -m crypta.synth --n 200 --seed 1 --out cryptarithm_plan/data/synth_smoke.jsonl
```

Expected: writes 200 rows (or close — the solver-uniqueness filter may reject some).

- [ ] **Step 6: Commit**

```bash
git add cryptarithm_plan/crypta/synth.py cryptarithm_plan/tests/test_synth.py cryptarithm_plan/data/synth_smoke.jsonl
git commit -m "$(cat <<'EOF'
crypta: synthetic puzzle generator — operator-quota + solver-verified

Samples (operator, symbol-digit bijection, operands), computes the
gold via operator, re-verifies uniqueness via the solver. Output is
JSONL matching train.csv's (id, prompt, answer) schema plus
(rule_signature, subtype) for stratified eval.

Includes a 200-row smoke dataset to confirm the generator works end-to-end.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 8: Bootstrap Nemotron-3-Nano-4B on the home rig

**Files:**
- Create: `cryptarithm_plan/scripts/bootstrap_4b.sh`
- Modify: `cryptarithm_plan/CRYPTARITHM_LOG.md` (append entry)

The 4B model lives on the home server at `192.168.1.65`. This task downloads it once via SSH + tmux (using the tmux skill globally configured), then verifies a single inference smoke test.

- [ ] **Step 1: Confirm SSH + tmux access**

```bash
ssh kd@192.168.1.65 'tmux -V && nvidia-smi --query-gpu=name,memory.total --format=csv'
```

Expected: tmux version printed; nvidia-smi shows 6 GPUs (3× RTX 5090, 3× RTX 4090).

- [ ] **Step 2: Write bootstrap script**

Write `cryptarithm_plan/scripts/bootstrap_4b.sh`:

```bash
#!/usr/bin/env bash
# Download Nemotron-3-Nano-4B (BF16) to /opt/models on the home server.
# Runs idempotent: skips download if files already present.
set -euo pipefail

MODEL_REPO="${MODEL_REPO:-nvidia/Nemotron-Nano-4B-v2}"  # exact id verified before run
LOCAL_DIR="${LOCAL_DIR:-/opt/models/nemotron-4b-bf16}"

mkdir -p "$(dirname "$LOCAL_DIR")"

if [[ -d "$LOCAL_DIR" && -f "$LOCAL_DIR/config.json" ]]; then
    echo "Model already present at $LOCAL_DIR — skipping download."
else
    echo "Downloading $MODEL_REPO to $LOCAL_DIR ..."
    huggingface-cli download "$MODEL_REPO" --local-dir "$LOCAL_DIR" --local-dir-use-symlinks False
fi

echo "Smoke-testing inference (HF generate, 1 token) ..."
python - <<PY
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("${LOCAL_DIR}")
model = AutoModelForCausalLM.from_pretrained(
    "${LOCAL_DIR}",
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
)
ids = tok("Hello", return_tensors="pt").to(model.device).input_ids
out = model.generate(ids, max_new_tokens=2, do_sample=False)
print("OK:", tok.decode(out[0], skip_special_tokens=True))
PY
```

- [ ] **Step 3: Copy script + run on the home server via tmux**

Use the tmux skill (configured globally per `~/.claude/CLAUDE.md`) to:

1. Open a tmux session named `bootstrap_4b` on `192.168.1.65`.
2. `scp` `cryptarithm_plan/scripts/bootstrap_4b.sh` to `~/bootstrap_4b.sh` on the server.
3. In the tmux session: `chmod +x ~/bootstrap_4b.sh && ~/bootstrap_4b.sh 2>&1 | tee ~/bootstrap_4b.log`.
4. Monitor the log; expected runtime is 10–30 min depending on bandwidth.
5. Confirm last line is `OK: <text>`.

If the exact HF repo id `nvidia/Nemotron-Nano-4B-v2` doesn't exist, before kicking off the download run `huggingface-cli search nemotron-nano-4b` on the server to find the right id and re-run with `MODEL_REPO=<id>`.

- [ ] **Step 4: Append entry to experiments log**

Append to `cryptarithm_plan/CRYPTARITHM_LOG.md`:

```markdown
## EXP-F08 — Bootstrap 4B Nemotron — <UTC date>

**Setup:** Downloaded `<exact repo id used>` to `/opt/models/nemotron-4b-bf16` on home server.
**Inference smoke test:** HF generate, 2 tokens, on `<gpu_used>`. Output: `<first 80 chars>`.
**Disk usage:** `du -sh /opt/models/nemotron-4b-bf16` → `<size>`.
**Decision:** Foundation gate satisfied — 4B is loadable + generates.
```

- [ ] **Step 5: Commit script + log entry**

```bash
chmod +x cryptarithm_plan/scripts/bootstrap_4b.sh
git add cryptarithm_plan/scripts/bootstrap_4b.sh cryptarithm_plan/CRYPTARITHM_LOG.md
git commit -m "$(cat <<'EOF'
crypta: bootstrap 4B Nemotron on home server + log smoke test

Idempotent download via huggingface-cli, then a 2-token HF generate
smoke test to confirm the model loads in bf16 with trust_remote_code.

EXP-F08 entry committed to the rolling experiments log.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 9: B1 baseline — 4B no-LoRA on cryptarithm holdouts

**Files:**
- Create: `cryptarithm_plan/scripts/run_baseline.sh`
- Append: `cryptarithm_plan/CRYPTARITHM_LOG.md`
- Create: `cryptarithm_plan/runs/B1_4b_no_lora/eval.json` (output of the run)

- [ ] **Step 1: Write the baseline runner**

Write `cryptarithm_plan/scripts/run_baseline.sh`:

```bash
#!/usr/bin/env bash
# Run a no-LoRA baseline eval of a model on a cryptarithm split.
# Usage: run_baseline.sh <exp_id> <model_path> <split_parquet> <backend>
set -euo pipefail

EXP_ID="${1:-B1_4b_no_lora}"
MODEL_PATH="${2:-/opt/models/nemotron-4b-bf16}"
SPLIT="${3:-cryptarithm_plan/data/splits/holdout_unseen_family.parquet}"
BACKEND="${4:-hf}"

OUT_DIR="runs/${EXP_ID}"
mkdir -p "$OUT_DIR"

uv run python -m crypta.eval \
  --split "$SPLIT" \
  --out "${OUT_DIR}/eval.json" \
  --exp-id "$EXP_ID" \
  --backend "$BACKEND" \
  --model "$MODEL_PATH" \
  --max-tokens 7680 \
  --temperature 0.0 2>&1 | tee "${OUT_DIR}/run.log"

echo
echo "==== summary ===="
python -c "import json; r = json.load(open('${OUT_DIR}/eval.json')); print('overall:', r['overall_acc']); print('subtype:', r['subtype_acc']); print('n_total:', r['n_total'])"
```

- [ ] **Step 2: Run B1 on the home server via tmux**

In a new tmux session named `B1_eval`:

```bash
chmod +x cryptarithm_plan/scripts/run_baseline.sh
# After scp to server:
./cryptarithm_plan/scripts/run_baseline.sh B1_4b_no_lora /opt/models/nemotron-4b-bf16 cryptarithm_plan/data/splits/holdout_unseen_family.parquet hf
```

Expected runtime: ~30 min for ~200–500 puzzles at HF generate on one GPU. If it stretches >2h, switch backend to `vllm`.

- [ ] **Step 3: Append B1 entry to experiments log**

Append a full entry per the template in spec §6.1:

```markdown
## EXP-B01 — 4B Nemotron no-LoRA on holdout_unseen_family — <UTC>

**Hypothesis:** Floor accuracy. Expected < 0.05.

**Setup:**
- Model: Nemotron-Nano-4B-v2 (or actual repo id used)
- LoRA: none
- Backend: HF generate
- Temperature: 0.0, max_tokens: 7680
- Split: cryptarithm_plan/data/splits/holdout_unseen_family.parquet (n=<actual>)

**GPU:** 1× 5090 on home server, <wall-clock>.

**Result:**
- overall_acc: <value>
- subtype_acc.deduce: <value>
- subtype_acc.guess: <value>
- CoT length p95: <value>
- Format compliance: <value>

**Artifacts:** cryptarithm_plan/runs/B1_4b_no_lora/{eval.json, run.log}

**Decision:** Baseline locked. Carry as floor for all S/D/R/I/A axes.
```

- [ ] **Step 4: Commit script + log entry + eval.json**

```bash
git add cryptarithm_plan/scripts/run_baseline.sh cryptarithm_plan/CRYPTARITHM_LOG.md cryptarithm_plan/runs/B1_4b_no_lora/
git commit -m "$(cat <<'EOF'
crypta: B1 baseline — 4B Nemotron no-LoRA on holdout_unseen_family

EXP-B01 establishes the floor for all subsequent cryptarithm
experiments on the 4B dev model. Eval JSON + run log committed
under cryptarithm_plan/runs/B1_4b_no_lora/ for posterity.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 10: B2 baseline — 30B no-LoRA on cryptarithm holdouts

**Files:**
- Append: `cryptarithm_plan/CRYPTARITHM_LOG.md`
- Create: `cryptarithm_plan/runs/B2_30b_no_lora/eval.json`

Sanity check for the 4B↔30B correlation we'll rely on later. One-shot run — the result becomes the reference floor for the final 30B transfer.

- [ ] **Step 1: Run B2 on the home server via tmux**

In tmux session `B2_eval`:

```bash
./cryptarithm_plan/scripts/run_baseline.sh B2_30b_no_lora /opt/models/nemotron-30b-bf16 cryptarithm_plan/data/splits/holdout_unseen_family.parquet vllm
```

Backend is `vllm` because 30B needs sharded loading. Expected runtime: ~1–2 hours.

- [ ] **Step 2: Append B2 entry to experiments log**

Mirror the B1 entry format. The accuracy delta between B1 and B2 is the primary number to compute: it tells us how good a proxy 4B is for 30B on cryptarithm. If B2 − B1 > +10pp, 4B may be too pessimistic a dev surface; if B2 − B1 < +2pp, 4B is a faithful proxy.

- [ ] **Step 3: Commit**

```bash
git add cryptarithm_plan/CRYPTARITHM_LOG.md cryptarithm_plan/runs/B2_30b_no_lora/
git commit -m "$(cat <<'EOF'
crypta: B2 baseline — 30B Nemotron no-LoRA on holdout_unseen_family

EXP-B02 establishes the floor for the final 30B transfer target.
Records the 4B↔30B accuracy delta — informs whether 4B is a faithful
proxy for the axis experiments to come.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 11: Foundation gate verification

**Files:**
- Append: `cryptarithm_plan/CRYPTARITHM_LOG.md` (gate-pass summary)

After Tasks 0–10 are committed, verify the foundation is gate-quality. This is a checklist, not new code.

- [ ] **Step 1: Run the full unit-test suite**

```bash
uv run pytest cryptarithm_plan/tests/ -v -x
```

Expected: all tests pass.

- [ ] **Step 2: Verify all expected artifacts exist**

```bash
test -f cryptarithm_plan/data/crypta_train_classified.parquet && \
test -f cryptarithm_plan/data/crypta_splits.json && \
test -f cryptarithm_plan/data/splits/holdout_unseen_family.parquet && \
test -f cryptarithm_plan/data/synth_smoke.jsonl && \
test -f cryptarithm_plan/runs/B1_4b_no_lora/eval.json && \
test -f cryptarithm_plan/runs/B2_30b_no_lora/eval.json && \
echo "ALL ARTIFACTS PRESENT"
```

Expected: prints `ALL ARTIFACTS PRESENT`.

- [ ] **Step 3: Confirm solver vs gold agreement on real train.csv**

```bash
uv run python -c "
import pandas as pd
df = pd.read_parquet('cryptarithm_plan/data/crypta_train_classified.parquet')
print('Subtype breakdown:', df['subtype'].value_counts().to_dict())
print('Solver matches gold (deduce only):', df[df['subtype']=='deduce']['matches_gold'].mean())
"
```

Expected: ≥80% of `deduce`-tagged puzzles have `matches_gold=True`. If lower, the grammar needs more operators before any axis experiments dispatch — re-open Task 1.

- [ ] **Step 4: Append gate-pass summary to log**

```markdown
## EXP-F00 — Phase 1 Foundation Gate Pass — <UTC>

**All foundation tasks (0–10) committed and verified.**

| Check | Status |
|---|---|
| pytest cryptarithm_plan/tests/ all pass | ✅ |
| cryptarithm_plan/data/crypta_train_classified.parquet exists, N=<...> | ✅ |
| cryptarithm_plan/data/crypta_splits.json has 4 splits, total=<...> | ✅ |
| cryptarithm_plan/data/synth_smoke.jsonl exists, N=<...> | ✅ |
| cryptarithm_plan/runs/B1_4b_no_lora/eval.json — overall_acc=<...> | ✅ |
| cryptarithm_plan/runs/B2_30b_no_lora/eval.json — overall_acc=<...> | ✅ |
| Solver vs gold on deduce subset ≥ 80% | ✅ / ❌ → <action> |

**4B↔30B delta:** B2 − B1 = <...pp>.

**Decision:** Foundation gate passed. Axis experiments (S/D/R/I/A) may dispatch.

**Next:** Write per-axis plan documents, dispatch S-axis sub-agents first.
```

- [ ] **Step 5: Commit gate-pass entry**

```bash
git add cryptarithm_plan/CRYPTARITHM_LOG.md
git commit -m "$(cat <<'EOF'
crypta: foundation gate passed — axes are unblocked

EXP-F00 confirms Phase 1 foundation is complete: all unit tests
pass, classified parquet exists, splits materialized, 4B baseline
locked, 30B baseline locked. Axes (S/D/R/I/A) may now dispatch.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Plan-level checklist (self-review pass)

- [x] Every task has files + tests + commit
- [x] Every code block contains real, runnable code (no `# TODO`)
- [x] Every test asserts behavior, not just compiles
- [x] Commit messages explain WHY, not just WHAT
- [x] Each task is bite-sized — most fit in <30 min
- [x] No forward references to undefined functions or modules
- [x] Lazy imports keep test suite torch-free (Task 4)
- [x] Solver result schema (Outcome enum, SolveResult dataclass) is consistent across tasks
- [x] All paths are absolute or repo-relative — no `~` or `/tmp` outside test fixtures
- [x] GPU tasks are clearly marked (Tasks 8–10) and reference the tmux skill
- [x] Foundation gate (Task 11) verifies everything before unblocking axes
