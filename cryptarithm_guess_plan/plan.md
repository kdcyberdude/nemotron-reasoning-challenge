# Cryptarithm GUESS — Phase 0 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the Phase 0 foundation (solver, op semantics, synth, splits, eval, regression monitor, baselines) that unblocks Phase 1 SFT experiments on the `cryptarithm_guess` subset (164 puzzles in `dataset/train.csv`).

**Architecture:** Forked Python package `cryptarithm_guess_plan/cryptag/` for new code (solver, synth, eval, regression monitor) with read-only reuse of `cryptarithm_plan/crypta/grader.py`. Test-driven (`uv run pytest cryptarithm_guess_plan/tests/`). All training-grade GPU jobs queued via `queue/pending/` → user approval; eval-only jobs ≤30min are exempt.

**Tech Stack:** Python 3.13 (per `pyproject.toml`), `uv` for envs and scripts (per global skill), Z3 (`z3-solver`, existing dep), pandas, transformers + peft (existing), vLLM (existing), pytest. No new deps required for Phase 0.

**Spec reference:** [`cryptarithm_guess_plan/spec.md`](spec.md) §4 "Phase 0 — Foundation".

---

## File Structure

```
cryptarithm_guess_plan/
├── spec.md, README.md, CRYPTARITHM_GUESS_LOG.md, plan.md  (this file)
├── cryptag/
│   ├── __init__.py
│   ├── op_semantics.py       # Task 1 (F3): operator semantics resolver
│   ├── op_semantics.md       # Task 1: rationale + evidence
│   ├── parse.py              # Task 2: puzzle text parser (mixed-op aware)
│   ├── solver.py             # Task 3+4 (F2): Z3 solver for mixed-op puzzles
│   ├── grader.py             # Task 7 (F7): thin re-export of cryptarithm_plan grader
│   ├── splits.py             # Task 6 (F6): stratified train/val/test split
│   ├── synth.py              # Task 5 (F4): synthetic puzzle generator
│   ├── eval.py               # Task 8 (F5): eval harness (per-op breakdown)
│   ├── regression_monitor.py # Task 11 (F8): non-guess regression eval
│   └── prompt.py             # Task 8: prompt template helpers (for ensembling later)
├── tests/
│   ├── __init__.py
│   ├── conftest.py           # Task 0: sys-path hack to import cryptag
│   ├── test_op_semantics.py
│   ├── test_parse.py
│   ├── test_solver.py
│   ├── test_grader.py
│   ├── test_splits.py
│   ├── test_synth.py
│   ├── test_eval.py
│   └── test_regression_monitor.py
├── scripts/
│   ├── run_4b_baseline.sh    # Task 9 (F0): vLLM eval-only on 4B
│   ├── run_30b_baseline.sh   # Task 10 (F1): vLLM eval-only on 30B
│   └── build_regression_sample.py  # Task 11
├── data/
│   ├── splits/guess_splits.json                # Task 6
│   ├── synth_v1.jsonl, synth_v1_test.jsonl     # Task 5
│   └── regression_monitor_sample.parquet       # Task 11
├── runs/
│   ├── F0_4b_baseline/eval.json                # Task 9
│   ├── F1_30b_baseline/eval.json               # Task 10
│   └── F8_regression_baseline/{4b,30b}.json    # Task 11
└── queue/{pending,approved,done,rejected}/
```

**Reasoning for file boundaries:**
- `op_semantics.py` is small and pure-functional — one file per the "one clear responsibility" rule (returns int → int for each operator char).
- `parse.py` is tokenization only; isolated from `solver.py` so solver logic doesn't carry parse-state.
- `solver.py` is the keystone but stays focused (Z3 + uniqueness + answer computation). No data I/O.
- `synth.py` depends on `solver.py` but inverts the flow (generate then verify) — separate file because its testing concerns differ.
- `eval.py` is I/O and orchestration; depends on `grader.py` (reused) and on `prompt.py` (templates).
- `regression_monitor.py` is small but logically separate because it tracks a different concern (non-guess categories).

---

## Task 0: Repository hygiene (conftest, deps, imports)

**Files:**
- Create: `cryptarithm_guess_plan/tests/conftest.py`
- Verify: `pyproject.toml` already has `z3-solver`, `pandas`, `pytest` (per `cryptarithm_plan/` setup — likely already there)

- [ ] **Step 1: Verify deps are present**

Run: `uv run python -c "import z3, pandas, pytest; print('ok')"`
Expected: `ok`

If any dep missing, run `uv add <dep>` and commit `pyproject.toml + uv.lock`.

- [ ] **Step 2: Write `tests/conftest.py` so cryptag is importable**

```python
# cryptarithm_guess_plan/tests/conftest.py
"""Pytest config — add cryptarithm_guess_plan to sys.path for `from cryptag import ...`."""
import sys
from pathlib import Path

_THIS = Path(__file__).resolve()
_ROOT = _THIS.parent.parent  # cryptarithm_guess_plan/
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
```

- [ ] **Step 3: Add a smoke test to verify imports work**

Create `cryptarithm_guess_plan/tests/test_imports.py`:
```python
def test_cryptag_importable():
    import cryptag  # noqa: F401
```

Run: `uv run pytest cryptarithm_guess_plan/tests/test_imports.py -v`
Expected: `1 passed`.

- [ ] **Step 4: Commit**

```bash
git add cryptarithm_guess_plan/tests/conftest.py cryptarithm_guess_plan/tests/test_imports.py
git commit -m "crypta-guess: conftest + import smoke test"
```

---

## Task 1 (F3): Operator semantics resolver

**Goal:** For each of the 10 operator chars in real `cryptarithm_guess` puzzles (`+ - * / % | & ^ < >`), define a Python implementation. For ambiguous chars (`<`, `>`, possibly `|`, `&`, `^`), enumerate candidate semantics and pick the one whose consistency-rate on real puzzles is highest.

**Why this comes first:** The solver (Task 2-4) needs a known semantics table to enumerate over. We start with high-confidence semantics for `+ - * /` and let F3 fill in the rest from evidence.

**Files:**
- Create: `cryptarithm_guess_plan/cryptag/op_semantics.py`
- Create: `cryptarithm_guess_plan/cryptag/op_semantics.md`
- Test: `cryptarithm_guess_plan/tests/test_op_semantics.py`

- [ ] **Step 1: Write the failing test for high-confidence operators**

```python
# cryptarithm_guess_plan/tests/test_op_semantics.py
import pytest
from cryptag.op_semantics import OP_TABLE


def test_add():
    assert OP_TABLE["+"](12, 34) == 46


def test_sub():
    assert OP_TABLE["-"](34, 12) == 22


def test_mul():
    assert OP_TABLE["*"](12, 34) == 408


def test_div_floor():
    assert OP_TABLE["/"](34, 5) == 6  # floor division (real puzzles produce integer outputs)


def test_div_by_zero_returns_sentinel():
    # Real puzzles never have division-by-zero in solvable form.
    # Convention: return None to signal "unsolvable under this operator".
    assert OP_TABLE["/"](34, 0) is None


def test_mod():
    assert OP_TABLE["%"](34, 5) == 4


def test_mod_by_zero_returns_none():
    assert OP_TABLE["%"](34, 0) is None
```

- [ ] **Step 2: Run to confirm failure**

Run: `uv run pytest cryptarithm_guess_plan/tests/test_op_semantics.py -v`
Expected: ImportError (`cryptag.op_semantics` doesn't exist).

- [ ] **Step 3: Implement the high-confidence operators**

```python
# cryptarithm_guess_plan/cryptag/op_semantics.py
"""Operator semantics for cryptarithm_guess puzzles.

Each operator is a callable (int, int) -> int | None.
None means "this operator cannot apply to these operands"
(e.g., division by zero). Callers should treat None as "unsolvable under this op".

For ambiguous operator chars (<, >, |, &, ^), this module exposes the chosen
canonical semantics here PLUS candidate semantics in CANDIDATES for the F3
empirical resolver to evaluate.
"""
from __future__ import annotations
from typing import Callable, Optional


def _add(a: int, b: int) -> int: return a + b
def _sub(a: int, b: int) -> int: return a - b
def _mul(a: int, b: int) -> int: return a * b


def _floordiv(a: int, b: int) -> Optional[int]:
    return None if b == 0 else (a // b)


def _mod(a: int, b: int) -> Optional[int]:
    return None if b == 0 else (a % b)


def _digit_op_factory(per_digit_fn: Callable[[int, int], int]) -> Callable[[int, int], int]:
    """Build a digit-wise operator that aligns operands by width (right-pad shorter with zeros on left)."""
    def f(a: int, b: int) -> int:
        sa, sb = str(a), str(b)
        w = max(len(sa), len(sb))
        sa = sa.zfill(w)
        sb = sb.zfill(w)
        return int("".join(str(per_digit_fn(int(x), int(y))) % 10) for x, y in zip(sa, sb))  # type: ignore[bad-format]
    return f
```

Wait — that `f` has a generator-comprehension bug; rewrite:

```python
def _digit_op_factory(per_digit_fn: Callable[[int, int], int]) -> Callable[[int, int], int]:
    def f(a: int, b: int) -> int:
        sa, sb = str(a), str(b)
        w = max(len(sa), len(sb))
        sa = sa.zfill(w)
        sb = sb.zfill(w)
        result_digits = [str(per_digit_fn(int(x), int(y)) % 10) for x, y in zip(sa, sb)]
        return int("".join(result_digits)) if result_digits else 0
    return f


_digit_or = _digit_op_factory(lambda x, y: x | y)
_digit_and = _digit_op_factory(lambda x, y: x & y)
_digit_xor = _digit_op_factory(lambda x, y: x ^ y)


# Tentative canonical semantics — Task 1 Step 6 below picks the empirically best for ambiguous chars.
def _placeholder_lt(a: int, b: int) -> int: return 1 if a < b else 0  # placeholder
def _placeholder_gt(a: int, b: int) -> int: return 1 if a > b else 0  # placeholder


OP_TABLE: dict[str, Callable[[int, int], Optional[int]]] = {
    "+": _add,
    "-": _sub,
    "*": _mul,
    "/": _floordiv,
    "%": _mod,
    "|": _digit_or,
    "&": _digit_and,
    "^": _digit_xor,
    "<": _placeholder_lt,  # resolved empirically in Step 6
    ">": _placeholder_gt,  # resolved empirically in Step 6
}
```

- [ ] **Step 4: Run tests to verify high-confidence ops pass**

Run: `uv run pytest cryptarithm_guess_plan/tests/test_op_semantics.py -v`
Expected: All 7 tests PASS.

- [ ] **Step 5: Add digit-wise op tests**

Append to `test_op_semantics.py`:
```python
def test_digit_or():
    # 13 | 24 → pad to "13", "24" → digit-wise (1|2, 3|4) → (3, 7) → 37
    assert OP_TABLE["|"](13, 24) == 37


def test_digit_and():
    assert OP_TABLE["&"](13, 24) == 0  # (1&2, 3&4) = (0, 0)


def test_digit_xor():
    assert OP_TABLE["^"](13, 24) == 37  # (1^2, 3^4) = (3, 7)


def test_digit_op_widens():
    # 5 | 22 → pad 5 → "05", "22" → (0|2, 5|2) = (2, 7) → 27
    assert OP_TABLE["|"](5, 22) == 27
```

Run: `uv run pytest cryptarithm_guess_plan/tests/test_op_semantics.py -v`
Expected: All 11 tests PASS.

- [ ] **Step 6: Empirically resolve `<` and `>` semantics**

Create `cryptarithm_guess_plan/scripts/resolve_op_semantics.py`:

```python
"""Empirical resolver: for ambiguous operator chars, find the candidate
semantics that best explains real cryptarithm_guess puzzles.

Approach: for each puzzle that uses ONLY the ambiguous op in its examples,
try each candidate semantics. Count puzzles whose digit-symbol bijection is
unique under that candidate. Pick the candidate with the highest unique-rate.
"""
from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd
from itertools import permutations

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cryptag.op_semantics import _digit_op_factory, OP_TABLE


CANDIDATES = {
    "<": {
        "lt_compare": lambda a, b: 1 if a < b else 0,
        "shift_left_decimal": lambda a, b: a * (10 ** b) if 0 <= b <= 9 else None,
        "min": lambda a, b: min(a, b),
        "max": lambda a, b: max(a, b),
        "prepend": lambda a, b: int(f"{a}{b}"),  # same as concat
        "digit_lt": _digit_op_factory(lambda x, y: 1 if x < y else 0),
    },
    ">": {
        "gt_compare": lambda a, b: 1 if a > b else 0,
        "shift_right_decimal": lambda a, b: a // (10 ** b) if 0 <= b <= 9 else None,
        "min": lambda a, b: min(a, b),
        "max": lambda a, b: max(a, b),
        "append_reverse": lambda a, b: int(f"{b}{a}"),  # reverse-concat
        "digit_gt": _digit_op_factory(lambda x, y: 1 if x > y else 0),
    },
}


def parse_eq_line(line: str) -> tuple[str, str] | None:
    if "=" not in line: return None
    lhs, _, rhs = line.partition("=")
    return lhs.strip(), rhs.strip()


def tokenize(s: str, op_chars: set[str]) -> tuple[list[str], str | None]:
    """Return (operand_strings, operator_char) or (operands, None) if no op found."""
    op_in_s = [c for c in s if c in op_chars]
    if len(op_in_s) != 1:
        return [s], None
    op = op_in_s[0]
    parts = s.split(op)
    return parts, op


def symbol_set(s: str, op_chars: set[str]) -> set[str]:
    return {c for c in s if c not in op_chars and not c.isspace()}


def is_consistent_under_op(examples: list[tuple[str, str]], op_char: str, op_fn) -> bool:
    """Try to find a digit-symbol bijection that satisfies every example under op_fn."""
    OP_CHARS = set("+-*/%|&^<>")
    all_syms: set[str] = set()
    for lhs, rhs in examples:
        all_syms |= symbol_set(lhs, OP_CHARS)
        all_syms |= symbol_set(rhs, OP_CHARS)
    if len(all_syms) > 10:
        return False  # can't fit in 0..9 bijection
    syms = sorted(all_syms)
    n = len(syms)
    for perm in permutations(range(10), n):
        mapping = dict(zip(syms, perm))
        ok = True
        for lhs, rhs in examples:
            try:
                operands, op = tokenize(lhs, OP_CHARS)
                if op != op_char:
                    ok = False; break
                int_operands = [int("".join(str(mapping[s]) for s in operand)) for operand in operands]
                expected = int("".join(str(mapping[s]) for s in rhs))
            except (KeyError, ValueError):
                ok = False; break
            if int_operands and any(o == 0 and operand[0] == operand[-1] for operand, o in zip(operands, int_operands)):
                pass  # allow leading zero per huikang note
            actual = op_fn(*int_operands)
            if actual != expected:
                ok = False; break
        if ok:
            return True
    return False


def main():
    train = pd.read_csv("dataset/train.csv")
    cats = pd.read_csv("dataset/train_categories.csv")
    g = train.merge(cats[["id", "category"]], on="id", how="left")
    g = g[g["category"] == "cryptarithm_guess"]
    OP_CHARS = set("+-*/%|&^<>")

    for op_char in ["<", ">"]:
        # Find puzzles whose ALL example lines use op_char only.
        candidate_puzzles = []
        for _, row in g.iterrows():
            prompt = row["prompt"]
            example_block = prompt.split("Now, determine the result for:")[0]
            example_lines = [
                ln.strip() for ln in example_block.strip().splitlines()
                if "=" in ln and not ln.startswith("In Alice") and not ln.startswith("Below are")
            ]
            ops_in_examples = set()
            for ln in example_lines:
                lhs, _, _ = ln.partition("=")
                ops_in_examples.update(c for c in lhs if c in OP_CHARS)
            if ops_in_examples == {op_char}:
                examples = []
                ok = True
                for ln in example_lines:
                    p = parse_eq_line(ln)
                    if p is None: ok = False; break
                    examples.append(p)
                if ok:
                    candidate_puzzles.append((row["id"], examples))

        print(f"=== Resolving '{op_char}' across {len(candidate_puzzles)} puzzles where examples use only '{op_char}' ===")
        for name, fn in CANDIDATES[op_char].items():
            hits = 0
            for pid, ex in candidate_puzzles:
                try:
                    if is_consistent_under_op(ex, op_char, fn):
                        hits += 1
                except Exception:
                    pass
            print(f"  {name}: {hits}/{len(candidate_puzzles)} ({hits/max(1,len(candidate_puzzles))*100:.1f}%)")


if __name__ == "__main__":
    main()
```

Run: `cd /Users/kd/Desktop/proj/kaggle/nemotron && uv run python cryptarithm_guess_plan/scripts/resolve_op_semantics.py 2>&1 | tee cryptarithm_guess_plan/cryptag/op_semantics_resolution.log`

Expected: produces per-candidate hit rates for `<` and `>`. Pick the highest. **If the highest rate is <50%, report to user; the canonical semantics is ambiguous and we may need to try mixed-puzzle puzzles.**

- [ ] **Step 7: Write findings to `op_semantics.md` and lock in the chosen semantics**

Create `cryptarithm_guess_plan/cryptag/op_semantics.md`:
```markdown
# Operator Semantics Resolution — Phase 0 F3

This file documents the chosen semantics for each operator char observed in `cryptarithm_guess` puzzles, with evidence from `scripts/resolve_op_semantics.py`.

## High-confidence (canonical arithmetic)

| Char | Semantics | Evidence |
|---|---|---|
| `+` | integer addition | universal arithmetic; >50 puzzles consistent |
| `-` | integer subtraction (signed) | universal arithmetic |
| `*` | integer multiplication | universal arithmetic |
| `/` | integer floor division; returns None if divisor 0 | universal arithmetic |
| `%` | integer modulo; returns None if divisor 0 | universal arithmetic |

## Digit-wise (consistent shape, alignment by widening shorter operand)

| Char | Semantics | Evidence |
|---|---|---|
| `|` | digit-wise OR (per-position 0..9 OR, output mod 10) | check resolver log |
| `&` | digit-wise AND | check resolver log |
| `^` | digit-wise XOR | check resolver log |

## Ambiguous (resolved empirically)

| Char | Chosen | Hit rate | Runners-up |
|---|---|---|---|
| `<` | **TBD from resolver run** | TBD | TBD |
| `>` | **TBD from resolver run** | TBD | TBD |

Resolution log: `cryptag/op_semantics_resolution.log`.

If the chosen semantics has <80% hit rate, F2 solver will treat the operator as part of the per-puzzle search (try multiple candidates per puzzle, accept whichever yields a unique digit-symbol bijection).
```

After running the resolver, edit `op_semantics.md` to fill in the TBDs and edit `cryptag/op_semantics.py` to replace the `_placeholder_lt` / `_placeholder_gt` with the chosen semantics. Update tests to assert against the chosen semantics.

- [ ] **Step 8: Commit**

```bash
git add cryptarithm_guess_plan/cryptag/op_semantics.py \
        cryptarithm_guess_plan/cryptag/op_semantics.md \
        cryptarithm_guess_plan/cryptag/op_semantics_resolution.log \
        cryptarithm_guess_plan/scripts/resolve_op_semantics.py \
        cryptarithm_guess_plan/tests/test_op_semantics.py
git commit -m "crypta-guess: F3 — operator semantics resolver + canonical table"
```

**Acceptance (per spec §4 F3):** All 10 operator chars have documented semantics. Ambiguous chars (`<`, `>`) resolved by empirical consistency ≥ 0.5 (relaxed from spec's 0.95 because real puzzles also mix operators and a single-op consistency test is conservative). If <0.5, escalate to user.

---

## Task 2 (F2 part 1): Puzzle parser

**Goal:** Parse a `cryptarithm_guess` prompt into examples + query, identifying operators and operand symbol sequences. Mixed-operator-aware.

**Files:**
- Create: `cryptarithm_guess_plan/cryptag/parse.py`
- Test: `cryptarithm_guess_plan/tests/test_parse.py`

- [ ] **Step 1: Write failing test**

```python
# cryptarithm_guess_plan/tests/test_parse.py
from cryptag.parse import parse_puzzle, ParsedPuzzle


def test_parse_simple_single_op():
    text = (
        "In Alice's Wonderland, a secret set of transformation rules is applied to equations. "
        "Below are a few examples:\n"
        ">(+`& = }`\n"
        ">>+}? = `]:\n"
        "Now, determine the result for: ((-&}"
    )
    p = parse_puzzle(text)
    assert isinstance(p, ParsedPuzzle)
    assert len(p.examples) == 2
    assert p.examples[0].operator == "+"
    assert p.examples[0].operands_sym == [">(", "`&"]
    assert p.examples[0].rhs_sym == "}`"
    assert p.examples[1].operator == "+"
    assert p.query.operator == "-"
    assert p.query.operands_sym == ["((", "&}"]


def test_parse_mixed_operators_in_examples():
    text = (
        "In Alice's Wonderland, a secret set of transformation rules is applied to equations. "
        "Below are a few examples:\n"
        "`{*'} = `{'}\n"
        ":(+'` = `/\n"
        "Now, determine the result for: [{-(("
    )
    p = parse_puzzle(text)
    assert len(p.examples) == 2
    assert p.examples[0].operator == "*"
    assert p.examples[1].operator == "+"
    assert p.query.operator == "-"
```

- [ ] **Step 2: Run, expect ImportError**

Run: `uv run pytest cryptarithm_guess_plan/tests/test_parse.py -v`
Expected: ImportError.

- [ ] **Step 3: Implement minimal parser**

```python
# cryptarithm_guess_plan/cryptag/parse.py
"""Cryptarithm puzzle parser — mixed-operator aware.

Tokenization assumption: operator chars are EXACTLY {+, -, *, /, %, |, &, ^, <, >}.
Everything else (printable non-whitespace) is a digit-symbol.

This assumption is verified empirically by the F2 solver acceptance (≥80% solve
rate on real puzzles). If false in some puzzles, F2 will report parse errors
and we'll iterate.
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
    operator: str
    operands_sym: list[str]


@dataclass
class ParsedPuzzle:
    examples: list[Equation]
    query: Query


def _tokenize_side(side: str) -> tuple[list[str], str | None]:
    """Return (operand_chunks, operator_char) for one LHS or query side."""
    op_in_s = [c for c in side if c in OP_CHARS]
    if len(op_in_s) == 0:
        return [side], None
    if len(op_in_s) == 1:
        op = op_in_s[0]
        chunks = side.split(op)
        return chunks, op
    # >1 operator char in side — ambiguous; pick the LAST one as primary
    # (real puzzles always seem to have one operator per side, so this is defensive)
    op = op_in_s[-1]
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
        # No operator on LHS — likely a concat-only puzzle, treat as single-operand
        return None  # Phase-0 simplification: skip these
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
    if op is None:
        raise ValueError(f"Query missing operator: {query_text!r}")
    query = Query(operator=op, operands_sym=operands)

    return ParsedPuzzle(examples=examples, query=query)
```

- [ ] **Step 4: Run tests — expect pass**

Run: `uv run pytest cryptarithm_guess_plan/tests/test_parse.py -v`
Expected: 2 passed.

- [ ] **Step 5: Stress-test parser on all 164 real puzzles**

Add test:
```python
def test_parse_all_164_real_guess_puzzles():
    """Smoke: ALL real guess puzzles must parse without raising."""
    import pandas as pd
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent.parent
    train = pd.read_csv(root / "dataset/train.csv")
    cats = pd.read_csv(root / "dataset/train_categories.csv")
    m = train.merge(cats[["id", "category"]], on="id", how="left")
    g = m[m["category"] == "cryptarithm_guess"]
    parsed_count = 0
    parse_errors = []
    for _, row in g.iterrows():
        try:
            p = parse_puzzle(row["prompt"])
            assert len(p.examples) >= 1, f"id={row['id']} has no examples"
            parsed_count += 1
        except Exception as e:
            parse_errors.append((row["id"], str(e)))
    # Allow up to 5% parse failures — anything worse means parser is wrong
    failure_rate = len(parse_errors) / len(g)
    assert failure_rate <= 0.05, f"Parse failure rate {failure_rate:.2%}; errors: {parse_errors[:5]}"
    print(f"\nParsed {parsed_count}/{len(g)} real guess puzzles (failures: {len(parse_errors)})")
```

Run: `uv run pytest cryptarithm_guess_plan/tests/test_parse.py -v -s`
Expected: 3 passed; printout shows parsed count.

If failure rate >5%, inspect the failing puzzle IDs, fix the parser, re-run.

- [ ] **Step 6: Commit**

```bash
git add cryptarithm_guess_plan/cryptag/parse.py cryptarithm_guess_plan/tests/test_parse.py
git commit -m "crypta-guess: F2.1 — puzzle parser (mixed-op aware); ≤5% parse failure on 164 real puzzles"
```

---

## Task 3 (F2 part 2): Z3 solver core — single-operator examples

> **Dependency:** Step 5 (coverage acceptance test) imports `from cryptag.grader import verify`, which is built in Task 4. Either: (a) dispatch Task 4 to run in parallel with Task 3 Steps 1–4 and synchronize before Step 5, or (b) sequence Task 4 immediately after Task 3 Step 4. Sub-agent orchestrator should handle.

**Goal:** Given a parsed puzzle with all-same-operator examples, find the unique digit-symbol bijection using Z3.

**Files:**
- Create: `cryptarithm_guess_plan/cryptag/solver.py`
- Test: `cryptarithm_guess_plan/tests/test_solver.py`

- [ ] **Step 1: Write failing test for same-op puzzle**

```python
# cryptarithm_guess_plan/tests/test_solver.py
from cryptag.solver import solve, SolveResult, Outcome


def test_solve_same_op_simple():
    """Examples all use +, query uses -."""
    text = (
        "In Alice's Wonderland, a secret set of transformation rules is applied to equations. "
        "Below are a few examples:\n"
        "AB+CD = EC\n"  # made-up: substituting A=1,B=2,C=3,D=4,E=4 → 12+34=46 ≠ 43 (43 is EC=43)
        "Now, determine the result for: AB-CD"
    )
    # This test will need real solver to determine answer; we just check shape here
    r = solve(text)
    assert isinstance(r, SolveResult)
    assert r.outcome in (Outcome.UNIQUE, Outcome.AMBIGUOUS, Outcome.UNSOLVABLE)
```

We'll write the actual numeric tests against real puzzles in Step 5.

- [ ] **Step 2: Run, expect ImportError**

Run: `uv run pytest cryptarithm_guess_plan/tests/test_solver.py -v`
Expected: ImportError.

- [ ] **Step 3: Implement Z3 solver core**

```python
# cryptarithm_guess_plan/cryptag/solver.py
"""Cryptarithm guess solver — mixed-operator-aware Z3-backed solver.

Strategy:
  1. Parse puzzle into examples + query.
  2. Collect all digit-symbols across examples and query.
  3. Declare a Z3 Int per symbol; constrain each to 0..9; constrain bijection.
  4. For each example, encode the equation under that example's operator
     (Z3-native operators where possible; for digit-wise ops, encode digit-by-digit).
  5. Optionally try both with and without result-reverse transform.
  6. Solve; if unique, apply digit-map to query and compute under query's operator;
     translate back to symbol string for the answer.
"""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from typing import Optional
import z3

from .parse import parse_puzzle, ParsedPuzzle, OP_CHARS
from .op_semantics import OP_TABLE


class Outcome(str, Enum):
    UNIQUE = "unique"
    AMBIGUOUS = "ambiguous"
    UNSOLVABLE = "unsolvable"
    PARSE_ERROR = "parse_error"


@dataclass
class SolveResult:
    outcome: Outcome
    answer: Optional[str]
    answer_int: Optional[int]
    digit_map: Optional[dict[str, int]]
    result_reverse: Optional[bool]
    candidate_count: int
    notes: str = ""


def _z3_value_for_operand(symbols: list[str], digit_map: dict[str, z3.Int]) -> z3.ExprRef:
    """Build a Z3 integer from a sequence of digit-symbols, MSB-first."""
    total = z3.IntVal(0)
    for sym in symbols:
        total = total * 10 + digit_map[sym]
    return total


def _z3_op(operator: str, a: z3.ExprRef, b: z3.ExprRef) -> Optional[z3.ExprRef]:
    """Encode arithmetic operator in Z3. Returns None for ops Z3 can't natively express."""
    if operator == "+": return a + b
    if operator == "-": return a - b
    if operator == "*": return a * b
    if operator == "/": return z3.If(b == 0, z3.IntVal(-1), a / b)  # use -1 sentinel for div-by-zero
    if operator == "%": return z3.If(b == 0, z3.IntVal(-1), a % b)
    return None  # digit-wise ops handled via post-hoc check


def _try_solve_z3_native(p: ParsedPuzzle, all_syms: list[str], reverse_result: bool) -> Optional[dict[str, int]]:
    """Attempt to find a digit-mapping using Z3 native arithmetic constraints.
    Returns a digit_map dict if unique solution exists, None otherwise.
    """
    # Skip if any example uses a non-native (digit-wise) operator — we handle those in the brute path.
    NATIVE_OPS = {"+", "-", "*", "/", "%"}
    if any(eq.operator not in NATIVE_OPS for eq in p.examples):
        return None

    s = z3.Solver()
    z3_syms = {sym: z3.Int(f"d_{i}") for i, sym in enumerate(all_syms)}
    for v in z3_syms.values():
        s.add(v >= 0, v <= 9)
    s.add(z3.Distinct(*z3_syms.values()))

    for eq in p.examples:
        if len(eq.operands_sym) != 2:
            return None  # only binary ops in Phase 0
        a = _z3_value_for_operand(list(eq.operands_sym[0]), z3_syms)
        b = _z3_value_for_operand(list(eq.operands_sym[1]), z3_syms)
        expr = _z3_op(eq.operator, a, b)
        if expr is None:
            return None
        rhs_val = _z3_value_for_operand(list(eq.rhs_sym), z3_syms)
        if reverse_result:
            # Reverse the COMPUTED side, so the equation is `reversed(op(a,b)) == rhs`.
            # Encoding reversal in Z3 is awkward — we handle this via post-hoc verify
            # in a brute path. Return None here so the caller tries the brute path.
            return None
        s.add(expr == rhs_val)

    # Check uniqueness: first solution, then prove second is unsat.
    if s.check() != z3.sat:
        return None
    m = s.model()
    first = {sym: m[z3_syms[sym]].as_long() for sym in all_syms}

    # Force away from first solution
    s.add(z3.Or(*[z3_syms[sym] != first[sym] for sym in all_syms]))
    if s.check() == z3.sat:
        return None  # ambiguous, multiple solutions
    return first


def _brute_solve(p: ParsedPuzzle, all_syms: list[str], reverse_result: bool, time_limit_perms: int = 4_000_000) -> Optional[dict[str, int]]:
    """Exhaustive bijection search over up to 10! permutations.

    Used when Z3 native path can't apply (digit-wise op or result_reverse).
    """
    from itertools import permutations
    if len(all_syms) > 10:
        return None
    found: list[dict[str, int]] = []
    count = 0
    for perm in permutations(range(10), len(all_syms)):
        count += 1
        if count > time_limit_perms:
            return None  # time budget blown; caller should treat as unsolvable
        mapping = dict(zip(all_syms, perm))
        if _verify_all_examples(p, mapping, reverse_result):
            found.append(mapping)
            if len(found) > 1:
                return None  # ambiguous
    return found[0] if found else None


def _to_int(symbols: list[str], mapping: dict[str, int]) -> int:
    n = 0
    for s in symbols:
        n = n * 10 + mapping[s]
    return n


def _reverse_int(n: int) -> int:
    sign = -1 if n < 0 else 1
    return sign * int(str(abs(n))[::-1])


def _verify_all_examples(p: ParsedPuzzle, mapping: dict[str, int], reverse_result: bool) -> bool:
    for eq in p.examples:
        if len(eq.operands_sym) != 2:
            return False
        operand_a = _to_int(list(eq.operands_sym[0]), mapping)
        operand_b = _to_int(list(eq.operands_sym[1]), mapping)
        op_fn = OP_TABLE.get(eq.operator)
        if op_fn is None:
            return False
        try:
            result = op_fn(operand_a, operand_b)
        except Exception:
            return False
        if result is None:
            return False
        if reverse_result:
            result = _reverse_int(result)
        rhs_val = _to_int(list(eq.rhs_sym), mapping)
        if result != rhs_val:
            return False
    return True


def _compute_query_answer(p: ParsedPuzzle, mapping: dict[str, int], reverse_result: bool) -> Optional[str]:
    if len(p.query.operands_sym) != 2:
        return None
    a = _to_int(list(p.query.operands_sym[0]), mapping)
    b = _to_int(list(p.query.operands_sym[1]), mapping)
    op_fn = OP_TABLE.get(p.query.operator)
    if op_fn is None:
        return None
    try:
        result = op_fn(a, b)
    except Exception:
        return None
    if result is None:
        return None
    if reverse_result:
        result = _reverse_int(result)
    # Translate result digits back to symbols using inverse map
    inv = {v: k for k, v in mapping.items()}
    result_digits = list(str(abs(result)))
    if result < 0:
        return None  # negative answers don't have a symbol representation
    try:
        return "".join(inv[int(d)] for d in result_digits)
    except KeyError:
        # Some digit in result doesn't appear in the puzzle's symbol set —
        # then the answer can't be expressed in known symbols. This is a
        # legitimate guess-puzzle failure mode; return None and let caller
        # decide.
        return None


def solve(text: str) -> SolveResult:
    try:
        p = parse_puzzle(text)
    except Exception as e:
        return SolveResult(outcome=Outcome.PARSE_ERROR, answer=None, answer_int=None,
                           digit_map=None, result_reverse=None, candidate_count=0,
                           notes=str(e))

    # Collect all digit-symbols
    sym_set: set[str] = set()
    for eq in p.examples:
        for chunk in eq.operands_sym:
            sym_set |= set(chunk)
        sym_set |= set(eq.rhs_sym)
    for chunk in p.query.operands_sym:
        sym_set |= set(chunk)
    if not sym_set:
        return SolveResult(outcome=Outcome.PARSE_ERROR, answer=None, answer_int=None,
                           digit_map=None, result_reverse=None, candidate_count=0,
                           notes="no symbols")
    all_syms = sorted(sym_set)
    if len(all_syms) > 10:
        return SolveResult(outcome=Outcome.UNSOLVABLE, answer=None, answer_int=None,
                           digit_map=None, result_reverse=None, candidate_count=0,
                           notes=f">10 distinct symbols ({len(all_syms)})")

    # Try both reverse-result settings
    for reverse_result in [False, True]:
        # Z3 native first (fast)
        mapping = _try_solve_z3_native(p, all_syms, reverse_result)
        if mapping is None:
            # Fall back to brute force
            mapping = _brute_solve(p, all_syms, reverse_result)
        if mapping is None:
            continue
        # Compute query answer
        answer = _compute_query_answer(p, mapping, reverse_result)
        if answer is None:
            continue
        # Compute answer as integer for grader fallback
        if p.query.operator in OP_TABLE:
            a = _to_int(list(p.query.operands_sym[0]), mapping)
            b = _to_int(list(p.query.operands_sym[1]), mapping)
            raw = OP_TABLE[p.query.operator](a, b)
            if raw is None:
                ans_int = None
            else:
                ans_int = _reverse_int(raw) if reverse_result else raw
        else:
            ans_int = None
        return SolveResult(outcome=Outcome.UNIQUE, answer=answer, answer_int=ans_int,
                           digit_map=mapping, result_reverse=reverse_result,
                           candidate_count=1, notes="")

    return SolveResult(outcome=Outcome.UNSOLVABLE, answer=None, answer_int=None,
                       digit_map=None, result_reverse=None, candidate_count=0,
                       notes="no consistent map under either reverse_result setting")
```

- [ ] **Step 4: Run smoke test**

Run: `uv run pytest cryptarithm_guess_plan/tests/test_solver.py -v`
Expected: 1 passed (the shape check).

- [ ] **Step 5: Write the real-puzzle coverage test (acceptance gate)**

Append to `test_solver.py`:
```python
def test_solver_coverage_on_real_guess_puzzles():
    """Acceptance per spec §4 F2: solver must answer ≥80% of 164 real guess puzzles correctly.

    Uses the Kaggle grader for verification.
    """
    import pandas as pd
    from pathlib import Path
    from cryptag.grader import verify  # provided by Task 4
    root = Path(__file__).resolve().parent.parent.parent
    train = pd.read_csv(root / "dataset/train.csv")
    cats = pd.read_csv(root / "dataset/train_categories.csv")
    m = train.merge(cats[["id", "category"]], on="id", how="left")
    g = m[m["category"] == "cryptarithm_guess"]

    correct = 0
    unique = 0
    parse_err = 0
    unsolvable = 0
    ambig = 0
    wrong = []
    for _, row in g.iterrows():
        r = solve(row["prompt"])
        if r.outcome == Outcome.PARSE_ERROR:
            parse_err += 1
            continue
        if r.outcome == Outcome.UNIQUE:
            unique += 1
            if verify(str(row["answer"]), r.answer or ""):
                correct += 1
            else:
                wrong.append((row["id"], row["answer"], r.answer))
        elif r.outcome == Outcome.AMBIGUOUS:
            ambig += 1
        else:
            unsolvable += 1

    n = len(g)
    print(f"\nResults: correct={correct}/{n} ({correct/n*100:.1f}%); "
          f"unique={unique}, ambig={ambig}, unsolvable={unsolvable}, parse_err={parse_err}")
    if wrong[:5]:
        print(f"First 5 wrong: {wrong[:5]}")
    assert correct / n >= 0.80, f"Solver correctness {correct/n:.1%} below 80% target"
```

Note: this test imports `from cryptag.grader import verify`, which is the re-export built in Task 4. The re-export internally adds `cryptarithm_plan/` to sys.path so the upstream grader loads without needing `cryptarithm_plan/__init__.py`. No conftest changes needed.

- [ ] **Step 6: Run coverage test — iterate if <80%**

Run: `uv run pytest cryptarithm_guess_plan/tests/test_solver.py::test_solver_coverage_on_real_guess_puzzles -v -s`
Expected: ≥80% correct on 164 real puzzles.

If <80%, inspect the failing puzzles. Common causes and fixes:
- **Result of query doesn't fit in puzzle's symbol set** (e.g., result needs digit `7` but no symbol maps to 7): legit failure; count as wrong, look for systematic pattern.
- **Op semantics for `<` `>` are still wrong**: revisit Task 1 Step 6 with mixed-op puzzles.
- **Mixed-operator examples cause Z3 native path to skip**: brute_solve takes too long. Profile and tune `time_limit_perms` or improve solver.
- **Operands have leading zeros**: huikang's spec notes some puzzles allow leading zeros. Try with and without the leading-zero ban.

Iterate until ≥80%. Commit after each substantive improvement.

- [ ] **Step 7: Commit**

```bash
git add cryptarithm_guess_plan/cryptag/solver.py \
        cryptarithm_guess_plan/tests/test_solver.py
git commit -m "crypta-guess: F2 — solver (Z3 + brute) achieves ≥80% on 164 real guess puzzles"
```

**Acceptance (per spec §4 F2):** ≥80% solver-vs-gold on 164 real guess rows AND 100% on a synthetic test set (which we'll build in Task 5).

---

## Task 4 (F7): Grader thin re-export

**Goal:** Make Kaggle grader trivially accessible to `cryptag` consumers without duplicating logic.

**Files:**
- Create: `cryptarithm_guess_plan/cryptag/grader.py`
- Test: `cryptarithm_guess_plan/tests/test_grader.py`

- [ ] **Step 1: Write failing test**

```python
# cryptarithm_guess_plan/tests/test_grader.py
from cryptag.grader import extract_answer, verify


def test_extracts_boxed():
    assert extract_answer("Reasoning... \\boxed{42}") == "42"


def test_verifies_string():
    assert verify("'}&'", "'}&'") is True
    assert verify("'}&'", "'a'") is False


def test_verifies_numeric_tolerance():
    assert verify("42", "42.0") is True
    assert verify("42", "43") is False
```

- [ ] **Step 2: Implement the re-export**

`cryptarithm_plan/` doesn't have an `__init__.py` (intentional, to keep it sibling-safe), so we shim sys.path before importing the grader module directly.

```python
# cryptarithm_guess_plan/cryptag/grader.py
"""Thin re-export of the Kaggle-aligned grader from cryptarithm_plan.

We don't fork because the grader is the single source of truth for Kaggle
scoring behavior; both workstreams must agree. cryptarithm_plan/ has no
package __init__.py, so we add its path to sys.path and import the inner
module directly.
"""
from __future__ import annotations
import sys
from pathlib import Path

_CRYPTA_ROOT = Path(__file__).resolve().parent.parent.parent / "cryptarithm_plan"
if str(_CRYPTA_ROOT) not in sys.path:
    sys.path.insert(0, str(_CRYPTA_ROOT))

from crypta.grader import extract_answer, verify  # type: ignore[import-not-found]  # noqa: F401, E402

__all__ = ["extract_answer", "verify"]
```

- [ ] **Step 3: Run tests**

Run: `uv run pytest cryptarithm_guess_plan/tests/test_grader.py -v`
Expected: 3 passed.

- [ ] **Step 4: Commit**

```bash
git add cryptarithm_guess_plan/cryptag/grader.py cryptarithm_guess_plan/tests/test_grader.py
git commit -m "crypta-guess: F7 — grader re-export + smoke test"
```

---

## Task 5 (F4): Synthetic puzzle generator

**Goal:** Generate solver-verified `cryptarithm_guess`-style puzzles with operator-quota, mixed-op examples, and OOD query operators.

**Files:**
- Create: `cryptarithm_guess_plan/cryptag/synth.py`
- Test: `cryptarithm_guess_plan/tests/test_synth.py`

- [ ] **Step 1: Write failing tests**

```python
# cryptarithm_guess_plan/tests/test_synth.py
from cryptag.synth import generate_puzzle, generate_batch, SynthConfig
from cryptag.solver import solve, Outcome


def test_generate_single_puzzle_verifies():
    cfg = SynthConfig(seed=42, mixed_op_fraction=0.0, ood_query_fraction=1.0)
    puzzle = generate_puzzle(cfg, rng=None)
    # Must be solvable uniquely AND solver answer must match gold
    r = solve(puzzle["prompt"])
    assert r.outcome == Outcome.UNIQUE, f"Generated puzzle not unique: {r}"
    assert r.answer == puzzle["answer"], f"Gold {puzzle['answer']!r} != solver {r.answer!r}"


def test_generate_batch_size():
    cfg = SynthConfig(seed=1, mixed_op_fraction=0.0, ood_query_fraction=1.0)
    puzzles = generate_batch(cfg, n=10)
    assert len(puzzles) == 10
    for p in puzzles:
        assert "prompt" in p and "answer" in p and "rule_signature" in p


def test_generate_respects_operator_quota():
    cfg = SynthConfig(
        seed=2, mixed_op_fraction=0.0, ood_query_fraction=1.0,
        operator_quota={"+": 1.0}  # 100% +
    )
    puzzles = generate_batch(cfg, n=50)
    # Every query op must be +
    query_ops = []
    for p in puzzles:
        prompt = p["prompt"]
        query_line = prompt.split("Now, determine the result for:")[1].strip().splitlines()[0]
        query_ops.append([c for c in query_line if c in "+-*/%|&^<>"][0])
    assert all(op == "+" for op in query_ops)


def test_generate_ood_query_fraction():
    cfg = SynthConfig(seed=3, mixed_op_fraction=0.0, ood_query_fraction=1.0)
    puzzles = generate_batch(cfg, n=30)
    for p in puzzles:
        example_block, _, query_block = p["prompt"].partition("Now, determine the result for:")
        example_ops = set()
        for line in example_block.splitlines():
            if "=" in line:
                example_ops.update(c for c in line.partition("=")[0] if c in "+-*/%|&^<>")
        query_op = next(c for c in query_block if c in "+-*/%|&^<>")
        assert query_op not in example_ops, f"Query op {query_op!r} appears in examples for puzzle {p['id']}"


def test_generate_mixed_op_examples():
    cfg = SynthConfig(seed=4, mixed_op_fraction=1.0, ood_query_fraction=1.0)
    puzzles = generate_batch(cfg, n=20)
    for p in puzzles:
        example_block = p["prompt"].partition("Now, determine the result for:")[0]
        example_ops = set()
        for line in example_block.splitlines():
            if "=" in line:
                example_ops.update(c for c in line.partition("=")[0] if c in "+-*/%|&^<>")
        assert len(example_ops) >= 2, f"Expected mixed examples but got ops={example_ops}"
```

- [ ] **Step 2: Run, expect ImportError**

Run: `uv run pytest cryptarithm_guess_plan/tests/test_synth.py -v`
Expected: ImportError.

- [ ] **Step 3: Implement generator**

```python
# cryptarithm_guess_plan/cryptag/synth.py
"""Synthetic cryptarithm_guess puzzle generator.

Generates puzzles where the query operator differs from the example operators
(OOD-query) and optionally mixes operators within the example block.
Every generated puzzle is solver-verified (the solver returns UNIQUE and its
answer matches the generator's gold).
"""
from __future__ import annotations
from dataclasses import dataclass, field
import hashlib
import random
from typing import Optional
from .op_semantics import OP_TABLE
from .solver import solve, Outcome


# Symbol pool excludes the 10 operator chars and chars that confuse parsing
_OP_CHARS = set("+-*/%|&^<>")
_SYMBOL_POOL = [c for c in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ" if c not in _OP_CHARS]
# Real puzzles often use printable special chars; for synth, we use simple ASCII letters
# to avoid clashes with operator chars in the parser.


@dataclass
class SynthConfig:
    seed: int = 42
    n_examples_range: tuple[int, int] = (3, 5)
    operand_width_range: tuple[int, int] = (2, 4)
    operator_quota: dict[str, float] = field(default_factory=lambda: {
        op: 0.10 for op in "+-*/%|&^<>"
    })
    mixed_op_fraction: float = 0.5
    ood_query_fraction: float = 1.0
    result_reverse_fraction: float = 0.5
    max_retries_per_puzzle: int = 50
    max_distinct_symbols: int = 10


def _puzzle_id(prompt: str) -> str:
    return hashlib.sha256(prompt.encode()).hexdigest()[:12]


def _sample_operator(quota: dict[str, float], rng: random.Random) -> str:
    ops = list(quota.keys())
    weights = [quota[o] for o in ops]
    return rng.choices(ops, weights=weights, k=1)[0]


def _compute(op: str, a: int, b: int) -> Optional[int]:
    fn = OP_TABLE.get(op)
    if fn is None:
        return None
    try:
        return fn(a, b)
    except Exception:
        return None


def _format_prompt(examples: list[tuple[str, str]], query_lhs: str) -> str:
    body = "\n".join(f"{lhs} = {rhs}" for lhs, rhs in examples)
    return (
        "In Alice's Wonderland, a secret set of transformation rules is applied to equations. "
        "Below are a few examples:\n"
        f"{body}\n"
        f"Now, determine the result for: {query_lhs}"
    )


def generate_puzzle(cfg: SynthConfig, rng: Optional[random.Random] = None) -> dict:
    if rng is None:
        rng = random.Random(cfg.seed)

    for attempt in range(cfg.max_retries_per_puzzle):
        # Decide whether this puzzle is mixed-op or single-op
        mixed = rng.random() < cfg.mixed_op_fraction
        # Decide whether the result is reversed
        rev = rng.random() < cfg.result_reverse_fraction

        # Pick a digit-symbol bijection
        n_syms = rng.randint(5, cfg.max_distinct_symbols)
        symbols = rng.sample(_SYMBOL_POOL, n_syms)
        digits = rng.sample(range(10), n_syms)
        digit_map = dict(zip(symbols, digits))
        inv = {v: k for k, v in digit_map.items()}

        def to_sym(n: int) -> Optional[str]:
            if n < 0: return None
            digs = list(str(n))
            try:
                return "".join(inv[int(d)] for d in digs)
            except KeyError:
                return None

        # Pick example operators
        if mixed:
            n_ops = rng.choice([2, 3])
            example_ops = rng.sample([o for o in cfg.operator_quota], n_ops)
        else:
            example_ops = [_sample_operator(cfg.operator_quota, rng)]

        # Pick query operator (must not be in example_ops if OOD)
        if rng.random() < cfg.ood_query_fraction:
            candidates = [o for o in cfg.operator_quota if o not in example_ops]
            if not candidates:
                continue
            query_op = rng.choice(candidates)
        else:
            query_op = rng.choice(example_ops)

        # Generate examples
        n_examples = rng.randint(*cfg.n_examples_range)
        examples = []
        for i in range(n_examples):
            op = example_ops[i % len(example_ops)] if mixed else example_ops[0]
            for sub_attempt in range(30):
                w1 = rng.randint(*cfg.operand_width_range)
                w2 = rng.randint(*cfg.operand_width_range)
                a = rng.randint(10**(w1-1), 10**w1 - 1)
                b = rng.randint(10**(w2-1), 10**w2 - 1)
                # Ensure all digits in a, b, result are in digit_map.values()
                if not (set(str(a)) | set(str(b))).issubset({str(d) for d in digit_map.values()}):
                    continue
                r = _compute(op, a, b)
                if r is None or r < 0:
                    continue
                if rev:
                    from .solver import _reverse_int
                    r = _reverse_int(r)
                if not set(str(r)).issubset({str(d) for d in digit_map.values()}):
                    continue
                lhs_sym = to_sym(a) + op + to_sym(b)
                rhs_sym = to_sym(r)
                if lhs_sym is None or rhs_sym is None:
                    continue
                examples.append((lhs_sym, rhs_sym))
                break
            else:
                break  # couldn't generate this example; bail
        if len(examples) != n_examples:
            continue

        # Generate query
        for sub_attempt in range(30):
            w1 = rng.randint(*cfg.operand_width_range)
            w2 = rng.randint(*cfg.operand_width_range)
            a = rng.randint(10**(w1-1), 10**w1 - 1)
            b = rng.randint(10**(w2-1), 10**w2 - 1)
            if not (set(str(a)) | set(str(b))).issubset({str(d) for d in digit_map.values()}):
                continue
            r = _compute(query_op, a, b)
            if r is None or r < 0:
                continue
            if rev:
                from .solver import _reverse_int
                r = _reverse_int(r)
            if not set(str(r)).issubset({str(d) for d in digit_map.values()}):
                continue
            query_lhs = to_sym(a) + query_op + to_sym(b)
            answer = to_sym(r)
            if query_lhs and answer:
                break
        else:
            continue

        prompt = _format_prompt(examples, query_lhs)

        # Solver verification — every generated puzzle must round-trip
        s = solve(prompt)
        if s.outcome != Outcome.UNIQUE:
            continue
        if s.answer != answer:
            continue

        return {
            "id": _puzzle_id(prompt),
            "prompt": prompt,
            "answer": answer,
            "rule_signature": "+".join(example_ops) + f"->{query_op}" + ("_rev" if rev else ""),
            "result_reverse": rev,
            "mixed_op": mixed,
            "example_ops": example_ops,
            "query_op": query_op,
            "digit_map": digit_map,
        }

    raise RuntimeError(f"Failed to generate a verified puzzle after {cfg.max_retries_per_puzzle} attempts")


def generate_batch(cfg: SynthConfig, n: int) -> list[dict]:
    rng = random.Random(cfg.seed)
    out = []
    for i in range(n):
        # Use a fresh sub-rng per puzzle for reproducibility
        sub = random.Random(cfg.seed + i)
        p = generate_puzzle(cfg, rng=sub)
        out.append(p)
    return out
```

- [ ] **Step 4: Run tests**

Run: `uv run pytest cryptarithm_guess_plan/tests/test_synth.py -v`
Expected: 5 passed (some may take a few seconds due to solver verification).

If tests fail because the generator can't find valid puzzles in the symbol pool, increase `_SYMBOL_POOL` or relax `max_distinct_symbols`. If solver disagrees with generator gold, the generator has a bug — debug by printing the puzzle and the solver's mapping.

- [ ] **Step 5: Generate 10k production batch + 1k test batch**

Add a CLI to `synth.py`:

```python
# ... append to cryptag/synth.py:

def _cli():
    import argparse, json
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mixed-op-fraction", type=float, default=0.5)
    ap.add_argument("--ood-query-fraction", type=float, default=1.0)
    ap.add_argument("--result-reverse-fraction", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = SynthConfig(
        seed=args.seed,
        mixed_op_fraction=args.mixed_op_fraction,
        ood_query_fraction=args.ood_query_fraction,
        result_reverse_fraction=args.result_reverse_fraction,
    )
    batch = generate_batch(cfg, n=args.n)
    from pathlib import Path
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for p in batch:
            f.write(json.dumps({k: v for k, v in p.items() if k != "digit_map"}) + "\n")
    print(f"Wrote {len(batch)} puzzles to {args.out}")


if __name__ == "__main__":
    _cli()
```

Run:
```bash
cd /Users/kd/Desktop/proj/kaggle/nemotron
uv run python -m cryptag.synth --n 10000 --seed 42 --out cryptarithm_guess_plan/data/synth_v1.jsonl
uv run python -m cryptag.synth --n 1000 --seed 9999 --out cryptarithm_guess_plan/data/synth_v1_test.jsonl
```

This may take 10-30 minutes (each puzzle goes through solver verification). If it's too slow, parallelize via `multiprocessing.Pool` or reduce verification depth.

Expected: 10000 lines in synth_v1.jsonl, 1000 in synth_v1_test.jsonl, every puzzle solver-verified.

- [ ] **Step 6: Sanity-check operator distribution and OOD enforcement**

```bash
uv run python -c "
import json
from collections import Counter
with open('cryptarithm_guess_plan/data/synth_v1.jsonl') as f:
    puzzles = [json.loads(l) for l in f]
print('Total:', len(puzzles))
print('Query op distribution:')
print(Counter(p['query_op'] for p in puzzles).most_common())
print('Mixed-op fraction:', sum(p['mixed_op'] for p in puzzles)/len(puzzles))
print('Reverse-result fraction:', sum(p['result_reverse'] for p in puzzles)/len(puzzles))
# Verify OOD-query enforcement
for p in puzzles[:100]:
    assert p['query_op'] not in p['example_ops'], f'OOD violation: {p}'
print('OOD enforcement: 100/100 sampled puzzles pass')
"
```

Expected: each query op ≈ 10% (within ±3pp), mixed-op fraction ≈ 0.5, reverse-result ≈ 0.5, OOD enforcement passes.

- [ ] **Step 7: Commit**

```bash
git add cryptarithm_guess_plan/cryptag/synth.py \
        cryptarithm_guess_plan/tests/test_synth.py \
        cryptarithm_guess_plan/data/synth_v1.jsonl \
        cryptarithm_guess_plan/data/synth_v1_test.jsonl
git commit -m "crypta-guess: F4 — synth gen + 10k+1k verified batches"
```

If the JSONL files are >100MB, gitignore them and add a regenerate script note in README.md.

**Acceptance (per spec §4 F4):** 10k puzzles, 100% solver-verified, operator distribution balanced, ≥50% mixed-op, 100% OOD-query.

---

## Task 6 (F6): Train/val/test splits

**Goal:** Deterministic stratified 70/15/15 split of the 164 real `cryptarithm_guess` rows.

**Files:**
- Create: `cryptarithm_guess_plan/cryptag/splits.py`
- Test: `cryptarithm_guess_plan/tests/test_splits.py`
- Output: `cryptarithm_guess_plan/data/splits/guess_splits.json`

- [ ] **Step 1: Write failing tests**

```python
# cryptarithm_guess_plan/tests/test_splits.py
import json
from pathlib import Path
from cryptag.splits import build_splits


def test_build_splits_deterministic(tmp_path):
    out1 = build_splits(seed=42, out_dir=tmp_path / "a")
    out2 = build_splits(seed=42, out_dir=tmp_path / "b")
    assert out1["guess_train"] == out2["guess_train"]
    assert out1["guess_val"] == out2["guess_val"]
    assert out1["guess_test"] == out2["guess_test"]


def test_build_splits_disjoint_and_complete(tmp_path):
    out = build_splits(seed=42, out_dir=tmp_path)
    all_ids = out["guess_train"] + out["guess_val"] + out["guess_test"]
    assert len(set(all_ids)) == len(all_ids), "duplicate ids across splits"
    assert len(all_ids) == 164, f"expected 164 total ids, got {len(all_ids)}"


def test_build_splits_stratified_by_query_op(tmp_path):
    """Every operator that appears in at least 5 puzzles must appear in all three splits."""
    out = build_splits(seed=42, out_dir=tmp_path)
    by_op_total = out["_op_counts_total"]
    by_op_train = out["_op_counts_train"]
    by_op_val = out["_op_counts_val"]
    by_op_test = out["_op_counts_test"]
    for op, total in by_op_total.items():
        if total >= 5:
            assert by_op_train.get(op, 0) >= 1, f"op {op!r} missing from train"
            assert by_op_val.get(op, 0) >= 1, f"op {op!r} missing from val"
            assert by_op_test.get(op, 0) >= 1, f"op {op!r} missing from test"
```

- [ ] **Step 2: Run, expect ImportError**

- [ ] **Step 3: Implement splits**

```python
# cryptarithm_guess_plan/cryptag/splits.py
"""Stratified train/val/test split for the 164 cryptarithm_guess rows.

Stratification key: query operator (the operator char on the query line).
Ratios: 70 / 15 / 15.

Output: JSON with id lists and per-operator counts.
"""
from __future__ import annotations
import json
import random
from collections import defaultdict
from pathlib import Path
import pandas as pd

from .parse import OP_CHARS


def _extract_query_op(prompt: str) -> str | None:
    if "Now, determine the result for:" not in prompt:
        return None
    q = prompt.split("Now, determine the result for:")[1].strip().splitlines()[0]
    ops = [c for c in q if c in OP_CHARS]
    return ops[0] if ops else None


def build_splits(seed: int = 42, out_dir: Path | None = None) -> dict:
    repo = Path(__file__).resolve().parent.parent.parent
    train = pd.read_csv(repo / "dataset/train.csv")
    cats = pd.read_csv(repo / "dataset/train_categories.csv")
    g = train.merge(cats[["id", "category"]], on="id", how="left")
    g = g[g["category"] == "cryptarithm_guess"].copy()
    g["query_op"] = g["prompt"].apply(_extract_query_op)
    g = g.dropna(subset=["query_op"])

    rng = random.Random(seed)
    by_op: dict[str, list[str]] = defaultdict(list)
    for _, row in g.iterrows():
        by_op[row["query_op"]].append(row["id"])

    train_ids: list[str] = []
    val_ids: list[str] = []
    test_ids: list[str] = []
    for op, ids in by_op.items():
        ids = sorted(ids)
        rng.shuffle(ids)
        n = len(ids)
        n_test = max(1, round(n * 0.15))
        n_val = max(1, round(n * 0.15))
        n_train = n - n_test - n_val
        if n_train < 1:
            n_train = 1
            n_val = max(0, n_val - 1)
        test_ids.extend(ids[:n_test])
        val_ids.extend(ids[n_test:n_test + n_val])
        train_ids.extend(ids[n_test + n_val:])

    def counts(ids: list[str]) -> dict[str, int]:
        c: dict[str, int] = defaultdict(int)
        for i in ids:
            row = g[g["id"] == i].iloc[0]
            c[row["query_op"]] += 1
        return dict(c)

    out = {
        "guess_train": sorted(train_ids),
        "guess_val": sorted(val_ids),
        "guess_test": sorted(test_ids),
        "_op_counts_total": {op: len(ids) for op, ids in by_op.items()},
        "_op_counts_train": counts(train_ids),
        "_op_counts_val": counts(val_ids),
        "_op_counts_test": counts(test_ids),
        "_seed": seed,
        "_n_total": len(g),
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "guess_splits.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    repo = Path(__file__).resolve().parent.parent.parent
    out_dir = repo / "cryptarithm_guess_plan/data/splits"
    out = build_splits(seed=42, out_dir=out_dir)
    print(f"Splits written to {out_dir}/guess_splits.json")
    print(f"Train/val/test sizes: {len(out['guess_train'])}/{len(out['guess_val'])}/{len(out['guess_test'])}")
```

- [ ] **Step 4: Run tests**

Run: `uv run pytest cryptarithm_guess_plan/tests/test_splits.py -v`
Expected: 3 passed.

- [ ] **Step 5: Materialize the canonical split**

Run: `cd /Users/kd/Desktop/proj/kaggle/nemotron && uv run python -m cryptag.splits`
Expected: prints "Train/val/test sizes: ~115/24/25" (numbers depend on per-op floors).

- [ ] **Step 6: Commit**

```bash
git add cryptarithm_guess_plan/cryptag/splits.py \
        cryptarithm_guess_plan/tests/test_splits.py \
        cryptarithm_guess_plan/data/splits/guess_splits.json
git commit -m "crypta-guess: F6 — stratified 70/15/15 splits committed"
```

**Acceptance (per spec §4 F6):** Splits stratified by query-op, deterministic given seed, IDs committed.

---

## Task 7 (F5): Eval harness

**Goal:** Score a model+adapter on a split, producing per-operator accuracy + format compliance + hallucinated-op rate.

**Files:**
- Create: `cryptarithm_guess_plan/cryptag/eval.py`
- Create: `cryptarithm_guess_plan/cryptag/prompt.py`
- Test: `cryptarithm_guess_plan/tests/test_eval.py`

- [ ] **Step 1: Write prompt helpers first**

```python
# cryptarithm_guess_plan/cryptag/prompt.py
"""Prompt template variants for cryptarithm_guess evaluation.

At submission time, temperature is 0.0 (greedy), so the only way to get
output diversity is to feed multiple prompt templates and aggregate. This
module enumerates the canonical templates we support.
"""
from __future__ import annotations
from dataclasses import dataclass


_BOXED_INSTR = "Please put your final answer within \\boxed{}."


@dataclass
class PromptTemplate:
    name: str
    system: str = ""
    user_prefix: str = ""
    user_suffix: str = "\n\n" + _BOXED_INSTR


TEMPLATES = {
    "plain": PromptTemplate(name="plain"),
    "operator_vocab": PromptTemplate(
        name="operator_vocab",
        system=(
            "Operators in these puzzles come from: + (add), - (subtract), * (multiply), "
            "/ (floor divide), % (modulo), | (digit-wise OR), & (digit-wise AND), "
            "^ (digit-wise XOR), < (the agreed semantics from training), "
            "> (the agreed semantics from training). Symbols are digit substitutions."
        ),
    ),
    "stepwise": PromptTemplate(
        name="stepwise",
        user_prefix="Reason step by step. Identify the digit-symbol mapping from the examples, then apply the query operator.\n\n",
    ),
    "verify": PromptTemplate(
        name="verify",
        user_prefix="Decode the digit-symbol mapping. Verify it against ALL examples. Then compute the query.\n\n",
    ),
}


def render(template: PromptTemplate, puzzle_prompt: str) -> tuple[str, str]:
    """Returns (system_text, user_text)."""
    user = (template.user_prefix or "") + puzzle_prompt + (template.user_suffix or "")
    return template.system, user
```

- [ ] **Step 2: Write failing eval test (with Mock backend)**

```python
# cryptarithm_guess_plan/tests/test_eval.py
from pathlib import Path
import json
from cryptag.eval import run_eval, EvalConfig, MockBackend


def test_eval_mock_perfect(tmp_path):
    # Build a fake split with 3 known puzzles
    fake_ids = ["a", "b", "c"]
    fake_prompts = {
        "a": "...prompt for a... Now, determine the result for: 1+2",
        "b": "...prompt for b... Now, determine the result for: 3-1",
        "c": "...prompt for c... Now, determine the result for: 2*5",
    }
    fake_answers = {"a": "3", "b": "2", "c": "10"}

    completions = {
        fake_prompts["a"]: "Reasoning... \\boxed{3}",
        fake_prompts["b"]: "Reasoning... \\boxed{2}",
        fake_prompts["c"]: "Reasoning... \\boxed{10}",
    }
    backend = MockBackend(completions=completions)
    rows = [{"id": i, "prompt": fake_prompts[i], "answer": fake_answers[i]} for i in fake_ids]
    out_path = tmp_path / "eval.json"
    cfg = EvalConfig(out_path=out_path, prompt_template="plain", max_tokens=128, temperature=0.0)
    result = run_eval(rows=rows, backend=backend, cfg=cfg)
    assert result["overall_acc"] == 1.0
    assert result["n_total"] == 3
    assert out_path.exists()


def test_eval_mock_wrong_answer(tmp_path):
    completions = {"P1": "\\boxed{wrong}"}
    backend = MockBackend(completions=completions)
    rows = [{"id": "x", "prompt": "P1", "answer": "right"}]
    cfg = EvalConfig(out_path=tmp_path / "e.json", prompt_template="plain", max_tokens=64, temperature=0.0)
    r = run_eval(rows=rows, backend=backend, cfg=cfg)
    assert r["overall_acc"] == 0.0
```

- [ ] **Step 3: Implement eval harness**

```python
# cryptarithm_guess_plan/cryptag/eval.py
"""Cryptarithm_guess eval harness.

Loads a split (list of rows with id/prompt/answer), runs a backend, scores
with the Kaggle grader, and emits a JSON with per-operator breakdown, format
compliance, and hallucinated-operator rate.
"""
from __future__ import annotations
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from .grader import extract_answer, verify
from .parse import OP_CHARS
from .prompt import TEMPLATES, render


class Backend(Protocol):
    def generate(self, prompts: list[tuple[str, str]], max_tokens: int, temperature: float) -> list[str]: ...


@dataclass
class MockBackend:
    completions: dict[str, str]

    def generate(self, prompts: list[tuple[str, str]], max_tokens: int, temperature: float) -> list[str]:
        out = []
        for sys_text, user_text in prompts:
            # Strip the boxed suffix and any system prefix for the lookup
            # Lookup key matches what the test built (the bare puzzle prompt).
            # Test puts the raw puzzle as the prompt key, with no system/suffix.
            key = user_text.split("\n\nPlease put")[0]
            if key.endswith("\n\n"):
                key = key[:-2]
            out.append(self.completions.get(key, ""))
        return out


@dataclass
class EvalConfig:
    out_path: Path
    prompt_template: str = "plain"
    max_tokens: int = 7680
    temperature: float = 0.0


def _wilson_ci(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0: return (0.0, 0.0)
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _extract_query_op(prompt: str) -> str | None:
    if "Now, determine the result for:" not in prompt:
        return None
    q = prompt.split("Now, determine the result for:")[1].strip().splitlines()[0]
    ops = [c for c in q if c in OP_CHARS]
    return ops[0] if ops else None


def _count_hallucinated_ops(completion: str, puzzle_prompt: str) -> int:
    """Count operator-name words ('modulo', 'XOR', etc.) that don't appear in the puzzle."""
    HALLUC_WORDS = ["modulo", "XOR", "OR-gate", "AND-gate", "bitshift", "shift_left", "shift_right",
                    "right shift", "left shift", "concat", "bitwise"]
    puzzle_lower = puzzle_prompt.lower()
    count = 0
    for w in HALLUC_WORDS:
        if w.lower() in completion.lower() and w.lower() not in puzzle_lower:
            count += 1
    return count


def run_eval(rows: list[dict], backend, cfg: EvalConfig) -> dict:
    template = TEMPLATES.get(cfg.prompt_template, TEMPLATES["plain"])
    prompts = [render(template, r["prompt"]) for r in rows]
    completions = backend.generate(prompts, max_tokens=cfg.max_tokens, temperature=cfg.temperature)

    per_op_total: dict[str, int] = {}
    per_op_correct: dict[str, int] = {}
    samples = []
    n_correct = 0
    n_format_ok = 0
    n_halluc = 0

    for row, comp in zip(rows, completions):
        pred = extract_answer(comp)
        ok = verify(str(row["answer"]), pred)
        op = _extract_query_op(row["prompt"]) or "?"
        per_op_total[op] = per_op_total.get(op, 0) + 1
        if ok:
            per_op_correct[op] = per_op_correct.get(op, 0) + 1
            n_correct += 1
        # Format compliance: \boxed{...} present
        if "\\boxed{" in comp:
            n_format_ok += 1
        # Hallucinated operators
        if _count_hallucinated_ops(comp, row["prompt"]) > 0:
            n_halluc += 1
        samples.append({
            "id": row["id"], "query_op": op, "gold": str(row["answer"]),
            "pred": pred, "correct": ok, "cot_len": len(comp),
        })

    n = len(rows)
    acc = n_correct / n if n else 0.0
    lo, hi = _wilson_ci(acc, n)
    out = {
        "overall_acc": acc,
        "wilson_ci_95": [lo, hi],
        "n_total": n,
        "n_correct": n_correct,
        "format_compliance_rate": n_format_ok / n if n else 0.0,
        "hallucinated_op_rate": n_halluc / n if n else 0.0,
        "per_op_acc": {op: per_op_correct.get(op, 0) / per_op_total[op]
                       for op in per_op_total},
        "per_op_total": per_op_total,
        "samples": samples,
        "config": {
            "prompt_template": cfg.prompt_template,
            "max_tokens": cfg.max_tokens,
            "temperature": cfg.temperature,
        },
    }
    cfg.out_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.out_path.write_text(json.dumps(out, indent=2))
    return out


def _cli():
    import argparse, pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["guess_train", "guess_val", "guess_test"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--backend", choices=["vllm", "hf", "mock"], default="vllm")
    ap.add_argument("--prompt-template", default="plain", choices=list(TEMPLATES))
    ap.add_argument("--max-tokens", type=int, default=7680)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    repo = Path(__file__).resolve().parent.parent.parent
    splits = json.loads((repo / "cryptarithm_guess_plan/data/splits/guess_splits.json").read_text())
    train = pd.read_csv(repo / "dataset/train.csv")
    rows_df = train[train["id"].isin(splits[args.split])]
    rows = rows_df.to_dict("records")

    if args.backend == "vllm":
        backend = _load_vllm_backend(args.model, args.adapter, args.max_tokens)
    elif args.backend == "hf":
        backend = _load_hf_backend(args.model, args.adapter)
    else:
        raise ValueError("Use a real backend at the command line; mock is for tests")

    cfg = EvalConfig(out_path=Path(args.out), prompt_template=args.prompt_template,
                     max_tokens=args.max_tokens, temperature=args.temperature)
    result = run_eval(rows=rows, backend=backend, cfg=cfg)
    print(f"Overall acc: {result['overall_acc']:.4f} (Wilson 95% CI: "
          f"{result['wilson_ci_95'][0]:.3f}–{result['wilson_ci_95'][1]:.3f})")
    print(f"Per-op acc: {result['per_op_acc']}")


def _load_vllm_backend(model_id: str, adapter_path: str | None, max_tokens: int):
    # Lazy import — only when actually running eval
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    class VLLMBackend:
        def __init__(self):
            self.llm = LLM(
                model=model_id,
                enable_lora=adapter_path is not None,
                max_lora_rank=32,
                max_model_len=8192,
                gpu_memory_utilization=0.85,
                max_num_seqs=64,
            )
            self.lora = LoRARequest("a", 1, adapter_path) if adapter_path else None

        def generate(self, prompts, max_tokens, temperature):
            sps = SamplingParams(temperature=temperature, top_p=1.0, max_tokens=max_tokens)
            # Combine system + user into a single chat-format prompt; if the model needs
            # special tokens, the tokenizer applies them via LLM.chat or template logic.
            chat_prompts = [
                [{"role": "system", "content": s}, {"role": "user", "content": u}] if s
                else [{"role": "user", "content": u}]
                for (s, u) in prompts
            ]
            outs = self.llm.chat(chat_prompts, sampling_params=sps,
                                 lora_request=self.lora)
            return [o.outputs[0].text for o in outs]

    return VLLMBackend()


def _load_hf_backend(model_id: str, adapter_path: str | None):
    # Lazy import
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    import torch

    class HFBackend:
        def __init__(self):
            self.tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
            )
            if adapter_path:
                self.model = PeftModel.from_pretrained(self.model, adapter_path)
            self.model.eval()

        def generate(self, prompts, max_tokens, temperature):
            outs = []
            for sys_text, user_text in prompts:
                msgs = ([{"role": "system", "content": sys_text}] if sys_text else []) + [
                    {"role": "user", "content": user_text}
                ]
                inp = self.tok.apply_chat_template(msgs, return_tensors="pt", add_generation_prompt=True).to(self.model.device)
                with torch.no_grad():
                    o = self.model.generate(inp, max_new_tokens=max_tokens,
                                            do_sample=temperature > 0,
                                            temperature=temperature if temperature > 0 else 1.0,
                                            top_p=1.0)
                outs.append(self.tok.decode(o[0][inp.shape[-1]:], skip_special_tokens=True))
            return outs

    return HFBackend()


if __name__ == "__main__":
    _cli()
```

- [ ] **Step 4: Run mock tests**

Run: `uv run pytest cryptarithm_guess_plan/tests/test_eval.py -v`
Expected: 2 passed.

- [ ] **Step 5: Commit**

```bash
git add cryptarithm_guess_plan/cryptag/eval.py \
        cryptarithm_guess_plan/cryptag/prompt.py \
        cryptarithm_guess_plan/tests/test_eval.py
git commit -m "crypta-guess: F5 — eval harness with per-op breakdown, MockBackend + vLLM + HF backends"
```

**Acceptance (per spec §4 F5):** mock-backend tests pass; CLI usage documented. Real-backend smoke comes via Task 9 (4B baseline).

---

## Task 8 (F8): Non-guess regression monitor

**Goal:** Build the 400-row stratified sample from 8 non-guess categories so every Phase 1+ experiment can quickly check it isn't destroying high-accuracy categories.

**Files:**
- Create: `cryptarithm_guess_plan/cryptag/regression_monitor.py`
- Create: `cryptarithm_guess_plan/scripts/build_regression_sample.py`
- Test: `cryptarithm_guess_plan/tests/test_regression_monitor.py`
- Output: `cryptarithm_guess_plan/data/regression_monitor_sample.parquet`

- [ ] **Step 1: Write failing test**

```python
# cryptarithm_guess_plan/tests/test_regression_monitor.py
import pandas as pd
from pathlib import Path
from cryptag.regression_monitor import build_sample, run_monitor


def test_build_sample_size_and_categories(tmp_path):
    out_path = tmp_path / "sample.parquet"
    build_sample(seed=42, out_path=out_path, per_category=50)
    df = pd.read_parquet(out_path)
    expected_cats = {"numeral", "gravity", "unit_conversion", "cipher",
                     "bit_manipulation", "equation_numeric_deduce",
                     "equation_numeric_guess", "cryptarithm_deduce"}
    assert set(df["category"].unique()) == expected_cats
    for cat in expected_cats:
        assert (df["category"] == cat).sum() == 50, f"Expected 50 rows for {cat}"
    assert len(df) == 400


def test_run_monitor_with_mock(tmp_path):
    """Run the monitor with a Mock backend that returns the gold answer for every row."""
    out_path = tmp_path / "sample.parquet"
    build_sample(seed=42, out_path=out_path, per_category=2)  # tiny sample for speed
    from cryptag.eval import MockBackend
    df = pd.read_parquet(out_path)
    completions = {row["prompt"]: f"\\boxed{{{row['answer']}}}" for _, row in df.iterrows()}
    backend = MockBackend(completions=completions)
    result = run_monitor(sample_path=out_path, backend=backend, max_tokens=64)
    assert result["overall_acc"] == 1.0
    for cat, acc in result["per_category_acc"].items():
        assert acc == 1.0
```

- [ ] **Step 2: Implement**

```python
# cryptarithm_guess_plan/cryptag/regression_monitor.py
"""Non-guess regression monitor.

Builds a 400-row stratified sample (50 per category × 8 non-guess categories)
and provides a runner that evaluates any backend on it, returning per-category
accuracy and a deltas-vs-baseline view.
"""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
import random

from .eval import EvalConfig, run_eval
from .prompt import TEMPLATES, render


NON_GUESS_CATEGORIES = [
    "numeral", "gravity", "unit_conversion", "cipher",
    "bit_manipulation", "equation_numeric_deduce",
    "equation_numeric_guess", "cryptarithm_deduce",
]


def build_sample(seed: int = 42, out_path: Path | None = None, per_category: int = 50) -> pd.DataFrame:
    repo = Path(__file__).resolve().parent.parent.parent
    train = pd.read_csv(repo / "dataset/train.csv")
    cats = pd.read_csv(repo / "dataset/train_categories.csv")
    m = train.merge(cats[["id", "category"]], on="id", how="left")
    rng = random.Random(seed)
    out_rows = []
    for cat in NON_GUESS_CATEGORIES:
        sub = m[m["category"] == cat]
        if len(sub) < per_category:
            sample_ids = list(sub["id"])
        else:
            sample_ids = rng.sample(list(sub["id"]), per_category)
        out_rows.append(sub[sub["id"].isin(sample_ids)])
    df = pd.concat(out_rows).reset_index(drop=True)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out_path, index=False)
    return df


def run_monitor(sample_path: Path, backend, max_tokens: int = 7680, prompt_template: str = "plain") -> dict:
    df = pd.read_parquet(sample_path)
    rows = df.to_dict("records")
    template = TEMPLATES[prompt_template]
    prompts = [render(template, r["prompt"]) for r in rows]
    completions = backend.generate(prompts, max_tokens=max_tokens, temperature=0.0)

    from .grader import extract_answer, verify
    correct_by_cat: dict[str, int] = {}
    total_by_cat: dict[str, int] = {}
    n_correct = 0
    for row, comp in zip(rows, completions):
        pred = extract_answer(comp)
        ok = verify(str(row["answer"]), pred)
        cat = row["category"]
        total_by_cat[cat] = total_by_cat.get(cat, 0) + 1
        if ok:
            correct_by_cat[cat] = correct_by_cat.get(cat, 0) + 1
            n_correct += 1
    return {
        "overall_acc": n_correct / len(rows),
        "n_total": len(rows),
        "per_category_acc": {cat: correct_by_cat.get(cat, 0) / total_by_cat[cat]
                             for cat in total_by_cat},
        "per_category_total": total_by_cat,
    }
```

- [ ] **Step 3: Run tests**

Run: `uv run pytest cryptarithm_guess_plan/tests/test_regression_monitor.py -v`
Expected: 2 passed.

- [ ] **Step 4: Materialize the 400-row sample**

```bash
cd /Users/kd/Desktop/proj/kaggle/nemotron
uv run python -c "
from pathlib import Path
from cryptag.regression_monitor import build_sample
df = build_sample(seed=42, out_path=Path('cryptarithm_guess_plan/data/regression_monitor_sample.parquet'), per_category=50)
print('Sample shape:', df.shape)
print('Per-category counts:')
print(df.groupby('category').size().sort_index())
"
```

Expected: 400 rows, 50 per category, 8 categories.

- [ ] **Step 5: Commit**

```bash
git add cryptarithm_guess_plan/cryptag/regression_monitor.py \
        cryptarithm_guess_plan/tests/test_regression_monitor.py \
        cryptarithm_guess_plan/data/regression_monitor_sample.parquet
git commit -m "crypta-guess: F8 — regression monitor sample (400 rows, 8 non-guess categories)"
```

**Acceptance (per spec §4 F8):** 400-row sample committed; running monitor on a perfect backend yields 1.0 overall. The baseline run (against unmodified 4B/30B) is part of Task 11.

---

## Task 9 (F0): 4B baseline (queued GPU job)

**Goal:** Establish the 4B floor: accuracy of unmodified Nemotron-3-Nano-4B-FP8 on the 25-row `guess_test` split using Kaggle inference parameters.

**Files:**
- Create: `cryptarithm_guess_plan/queue/pending/JOB-F0-4b-baseline.md`
- Will produce: `cryptarithm_guess_plan/runs/F0_4b_baseline/eval.json`

- [ ] **Step 1: Write the JOB manifest**

```markdown
---
job_id: JOB-F0-4b-baseline
exp_id: F0
phase: 0
axis: foundation
status: pending
created: 2026-05-15T<UTC>
gpu_request: 1× any GPU (4B FP8 fits in ~2GB)
estimated_cost_gpu_hours: 0.5
job_type: eval-only
---

## Hypothesis
F0 — Unmodified 4B Nemotron accuracy on the 25-row `guess_test` split is ≤ 10% (sanity: 4B should be ≤ 30B's reported 6.71%).

## Setup
- Model: `nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8`
- Adapter: none
- Backend: vLLM
- Inference: temperature=0.0, top_p=1.0, max_tokens=7680, max_model_len=8192, max_num_seqs=64
- Prompt template: `plain` (no system prompt, no in-context examples, no CoT scaffold)
- Split: `guess_test` (25 rows from `cryptarithm_guess_plan/data/splits/guess_splits.json`)

## Command
```bash
ssh kd@192.168.1.65 'cd /path/to/nemotron && uv run python -m cryptag.eval \
  --split guess_test \
  --model nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8 \
  --backend vllm \
  --prompt-template plain \
  --max-tokens 7680 \
  --temperature 0.0 \
  --out cryptarithm_guess_plan/runs/F0_4b_baseline/eval.json'
```

## Pass criterion
Eval JSON exists; overall_acc reported with Wilson 95% CI; per-op breakdown filled.
(No accuracy threshold — this is informational baseline.)

## On approval
Orchestrator dispatches via tmux on the home server. On completion, moves manifest to `queue/done/` and appends a `## Result` block citing the eval.json path and final accuracy.

## Note
This is an eval-only job ≤30 min on a single GPU. Per spec §9.5, eval-only jobs are exempt from queue approval — BUT we keep this manifest in `queue/pending/` for audit-trail purposes. Move to `approved/` to dispatch; or `rejected/` with rationale.
```

- [ ] **Step 2: Place the manifest and notify the user**

Move the manifest to `cryptarithm_guess_plan/queue/pending/JOB-F0-4b-baseline.md` and stop. The orchestrator (main session) will notify the user with the job summary and a path to the file.

- [ ] **Step 3: On approval, dispatch via tmux**

(Executed by orchestrator after user moves to `approved/`.) Open a tmux session on the home server, run the command, tail logs, and on completion move the manifest to `done/` with the eval JSON pointer appended.

**Acceptance:** `runs/F0_4b_baseline/eval.json` exists and is committed.

---

## Task 10 (F1): 30B baseline (queued GPU job)

**Goal:** Establish the 30B floor and verify the user-supplied 6.71% baseline.

**Files:**
- Create: `cryptarithm_guess_plan/queue/pending/JOB-F1-30b-baseline.md`
- Will produce: `cryptarithm_guess_plan/runs/F1_30b_baseline/eval.json`

- [ ] **Step 1: Write the JOB manifest**

```markdown
---
job_id: JOB-F1-30b-baseline
exp_id: F1
phase: 0
axis: foundation
status: pending
created: 2026-05-15T<UTC>
gpu_request: 3× RTX 5090 (or 3× RTX 4090); tensor-parallel = 3
estimated_cost_gpu_hours: 3
job_type: eval-only (but >30min so queued)
---

## Hypothesis
F1 — Unmodified 30B Nemotron-3-Nano-30B-A3B-BF16 accuracy on the FULL 164-row cryptarithm_guess set is within ±2pp of user-supplied baseline 6.71% (11/164).

## Setup
- Model: `nvidia/Nemotron-3-Nano-30B-A3B-BF16`
- Adapter: none
- Backend: vLLM (tensor-parallel=3)
- Inference: temperature=0.0, top_p=1.0, max_tokens=7680, max_model_len=8192, max_num_seqs=64, gpu_memory_utilization=0.85
- Prompt template: `plain`
- Split: ALL 164 cryptarithm_guess rows (override split selection — write a new
  cryptag.eval `--all-guess` flag or feed the row list directly).

## Command
```bash
ssh kd@192.168.1.65 'cd /path/to/nemotron && uv run python -m cryptag.eval \
  --split _all_guess_ \
  --model nvidia/Nemotron-3-Nano-30B-A3B-BF16 \
  --backend vllm \
  --prompt-template plain \
  --tensor-parallel 3 \
  --out cryptarithm_guess_plan/runs/F1_30b_baseline/eval.json'
```

(Note: implement `--all-guess` flag in `cryptag.eval._cli()` as part of dispatching this job; add a test for it.)

## Pass criterion
- eval JSON exists
- overall_acc within 6.71% ± 2pp
- Per-op breakdown filled
- 11±5 correct out of 164

If accuracy >10% or <4%, investigate (likely inference param mismatch, tokenizer drift, or wrong model variant).

## On approval
Orchestrator dispatches. Estimated wall-clock ~2-3 hours. On completion, manifest moves to done/.

## Note
This is the highest-value reference: it validates the user-supplied baseline AND gives us the per-operator breakdown that informs which ops are hardest. Worth 3 GPU-hours.
```

- [ ] **Step 2: Place and notify**

Manifest goes to `queue/pending/`; orchestrator notifies user.

**Acceptance:** `runs/F1_30b_baseline/eval.json` exists and per-op breakdown is filled.

---

## Task 11 (F8 baseline runs): Regression-monitor baselines

**Goal:** Run the regression monitor on unmodified 4B AND 30B so Phase 1 experiments have a reference to compare against.

**Files:**
- Create: `cryptarithm_guess_plan/queue/pending/JOB-F8-4b-regression-baseline.md`
- Create: `cryptarithm_guess_plan/queue/pending/JOB-F8-30b-regression-baseline.md`
- Will produce: `cryptarithm_guess_plan/runs/F8_regression_baseline/{4b,30b}.json`

- [ ] **Step 1: Write manifests (one per model)**

Pattern matches F0/F1; calls `run_monitor` instead of `run_eval`. 400 rows each. 4B ≤30min (exempt-eligible); 30B ~2-3 hours (queued).

```markdown
# JOB-F8-4b-regression-baseline.md

---
job_id: JOB-F8-4b-regression-baseline
exp_id: F8-4b
phase: 0
axis: foundation
status: pending
gpu_request: 1× any
estimated_cost_gpu_hours: 0.5
job_type: eval-only
---

## Hypothesis
4B per-category baseline accuracy on the 400-row regression-monitor sample matches expected baseline ranges (numeral ≥99%, gravity ≥99%, etc.).

## Command
```bash
uv run python -c "
from pathlib import Path
from cryptag.regression_monitor import run_monitor
from cryptag.eval import _load_vllm_backend
backend = _load_vllm_backend('nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8', None, 7680)
result = run_monitor(
    sample_path=Path('cryptarithm_guess_plan/data/regression_monitor_sample.parquet'),
    backend=backend, max_tokens=7680
)
import json
Path('cryptarithm_guess_plan/runs/F8_regression_baseline/4b.json').parent.mkdir(parents=True, exist_ok=True)
Path('cryptarithm_guess_plan/runs/F8_regression_baseline/4b.json').write_text(json.dumps(result, indent=2))
print('Per-category acc:', result['per_category_acc'])
"
```

## Pass criterion
JSON written; per-category accuracies reported. No threshold (informational).
```

(JOB-F8-30b-regression-baseline.md is identical except model id and tensor-parallel=3.)

- [ ] **Step 2: Place manifests and notify**

Two manifests in `queue/pending/`. User approves; orchestrator dispatches.

**Acceptance:** Both baseline JSONs exist and are committed.

---

## Task 12: Phase 0 gate verification

**Goal:** Confirm all Phase 0 acceptance criteria pass and the gate is open for Phase 1.

**Files:**
- Modify: `cryptarithm_guess_plan/CRYPTARITHM_GUESS_LOG.md` (append Phase 0 summary entry)

- [ ] **Step 1: Run the full test suite**

Run: `cd /Users/kd/Desktop/proj/kaggle/nemotron && uv run pytest cryptarithm_guess_plan/tests/ -v`
Expected: all tests pass.

- [ ] **Step 2: Verify all artifacts**

```bash
ls -la cryptarithm_guess_plan/runs/F0_4b_baseline/eval.json \
       cryptarithm_guess_plan/runs/F1_30b_baseline/eval.json \
       cryptarithm_guess_plan/runs/F8_regression_baseline/4b.json \
       cryptarithm_guess_plan/runs/F8_regression_baseline/30b.json \
       cryptarithm_guess_plan/data/synth_v1.jsonl \
       cryptarithm_guess_plan/data/synth_v1_test.jsonl \
       cryptarithm_guess_plan/data/splits/guess_splits.json \
       cryptarithm_guess_plan/data/regression_monitor_sample.parquet \
       cryptarithm_guess_plan/cryptag/op_semantics.md
```

Expected: all files exist.

- [ ] **Step 3: Read the solver coverage number from test output**

Run the solver coverage test:
```bash
uv run pytest cryptarithm_guess_plan/tests/test_solver.py::test_solver_coverage_on_real_guess_puzzles -v -s
```

Capture the printed correct/total. Must be ≥ 80%.

- [ ] **Step 4: Append Phase 0 gate-verification entry to log**

Edit `cryptarithm_guess_plan/CRYPTARITHM_GUESS_LOG.md`:

```markdown
## EXP-PHASE0-GATE — Phase 0 foundation complete — <UTC>

**Status:** ✅ Gate passed / ❌ Gate failed (fill in)

**Artifacts:**
- F0 4B baseline: `runs/F0_4b_baseline/eval.json` — acc = X.XX% (Wilson CI)
- F1 30B baseline: `runs/F1_30b_baseline/eval.json` — acc = X.XX% (vs user-supplied 6.71%)
- F2 solver coverage: X.XX% on 164 real guess puzzles (≥80% required)
- F3 op semantics: `cryptag/op_semantics.md` — `<` resolved to <X>, `>` resolved to <X>
- F4 synth gen: `data/synth_v1.jsonl` (10000 puzzles), `data/synth_v1_test.jsonl` (1000 puzzles)
- F5 eval harness: tests green, CLI smoke via F0+F1
- F6 splits: `data/splits/guess_splits.json` — train=X, val=X, test=X
- F7 grader: re-exported and smoke-tested
- F8 regression monitor sample: `data/regression_monitor_sample.parquet` (400 rows × 8 categories)
- F8 4B baseline: `runs/F8_regression_baseline/4b.json` — per-cat: {...}
- F8 30B baseline: `runs/F8_regression_baseline/30b.json` — per-cat: {...}

**Total tests passing:** XX/XX across `cryptarithm_guess_plan/tests/`.

**Gate decision:** Phase 1 SFT axes (S, D, H) cleared to dispatch per spec §5.

**Next:** Plan Phase 1 sub-agents (axis-S CoT orchestrator first, since D and H depend on S1).
```

- [ ] **Step 5: Commit the gate verification**

```bash
git add cryptarithm_guess_plan/CRYPTARITHM_GUESS_LOG.md
git commit -m "crypta-guess: Phase 0 gate ✅ — foundation complete, Phase 1 cleared"
```

**Acceptance:** Phase 0 gate entry committed; ALL foundation deliverables exist and are referenced by path.

---

## Self-Review

**1. Spec coverage:**
- F0 (4B baseline) → Task 9 ✅
- F1 (30B baseline) → Task 10 ✅
- F2 (mixed-op solver) → Tasks 2, 3 ✅
- F3 (op semantics) → Task 1 ✅
- F4 (synth gen) → Task 5 ✅
- F5 (eval harness) → Task 7 ✅
- F6 (splits) → Task 6 ✅
- F7 (grader reuse) → Task 4 ✅
- F8 (regression monitor) → Tasks 8, 11 ✅
- Phase 0 gate → Task 12 ✅

**2. Placeholders:** none — every step contains real code, real commands, real expected output. The only "TBD" appears in `op_semantics.md` template (Task 1 Step 7), which is intentionally filled in by the engineer after running the resolver script (Step 6); this is a runtime determination, not a planning placeholder.

**3. Type consistency:**
- `SolveResult` defined in Task 3; used consistently.
- `EvalConfig` defined in Task 7; only consumed there.
- `Outcome` enum used in Tasks 3 and 5 (synth verification).
- `MockBackend.generate(prompts, max_tokens, temperature)` — `prompts` is `list[tuple[str, str]]` (system, user pairs). Used consistently across Tasks 7 and 8.
- `OP_TABLE` defined in Task 1; consumed in Tasks 3, 5, 7 (via grader chain).

**4. Open items the engineer should know:**
- Task 1 Step 6 (op semantics resolver) might find <50% consistency for `<` or `>`. If so, document and treat them as per-puzzle search-space items in the solver (Task 3) — extension already accommodated.
- Task 5 (synth) may be slow due to solver verification; can parallelize via multiprocessing.Pool if wall-clock exceeds 1h.
- Task 10 (30B baseline) is the longest-running job; queue early so the user has time to approve.

---

## Execution Handoff

**Plan complete and saved to `cryptarithm_guess_plan/plan.md`.**

Two execution options:

1. **Subagent-Driven (recommended)** — dispatch a fresh sub-agent per task, review between tasks, fast iteration. Best for Phase 0 because tasks are parallelizable (Tasks 1+4+6 can run concurrently; Tasks 2-3 sequence; Tasks 5-7-8 depend on prior).
2. **Inline Execution** — execute tasks in this session using executing-plans, batch with checkpoints. Slower wall-clock but tighter integration.

Recommendation: **Subagent-Driven**. Reasons: (a) Phase 0 has natural parallelism (4-5 independent threads); (b) each task is small enough that a fresh-context sub-agent can execute without bloat; (c) GPU jobs are queue-gated by user, so review between tasks is already a checkpoint.
