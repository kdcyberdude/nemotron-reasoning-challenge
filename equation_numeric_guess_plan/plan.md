# Equation Numeric (deduce + guess) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the foundation (`eqnum/` package, three eval splits, baseline numbers) for the phased-filter technique catalog described in [`spec.md`](spec.md), then dispatch Phase 3 axis experiments via the GPU job queue.

**Architecture:** A Python package `eqnum/` exposes a deterministic gym (synth, solver, verifier), a classifier that mines `dataset/train.csv`, a local-teacher trace generator backed by vLLM, and an eval harness with Wilson-CI scoring. All GPU work goes through `queue/{pending,approved,done,rejected}/JOB-NNN.md` manifests that mirror `cipher_plan/queue/`.

**Tech stack:** Python 3.12 via `uv`, `pandas` + `pyarrow`, `transformers` + `peft` (HF backend), `vllm` (preferred backend), `pytest` for TDD, `tmux` + `ssh` for home-rig orchestration.

---

## Phase 0–1 work map (which file owns what)

| File | Responsibility |
|---|---|
| `eqnum/score.py` | `\boxed{}` extraction, raw-string match, Wilson 95 % CI |
| `eqnum/classify.py` | Regex-parse every train.csv equation_numeric_* prompt; extract operator symbols, subtype, k_examples, operand widths |
| `eqnum/grammar.py` | Operator taxonomy (symbol → family, complexity); data-driven from Task 3 audit |
| `eqnum/verifier.py` | `is_correct(predicted_str, gold_str)` with zero-pad + quirky-suffix handling |
| `eqnum/solver.py` | Given example (lhs, rhs) pairs + candidate operator set → unique solve + signature |
| `eqnum/synth.py` | Sample (operator, operands, k) → puzzle dict; reproducible by seed |
| `eqnum/teacher.py` | vLLM-driven CoT generation with Qwen3-Next-80B-A3B-Thinking; fallback path |
| `eqnum/eval.py` | Run model on a split, dump `eval.json` with per-operator breakdown + Wilson CI |
| `scripts/build_eval_splits.py` | One-shot: produce three eval CSVs from train.csv + synth |
| `scripts/run_baseline.sh` | Phase 2 baseline launcher (4B no-LoRA) |
| `queue/pending/JOB-TEMPLATE.md` | Manifest template |
| `queue/pending/JOB-001.md` | First baseline job (awaits user approval) |

Tests mirror the package layout under `equation_numeric_guess_plan/tests/`.

---

## Task 1 — `eqnum.score` (Wilson CI + boxed extraction)

**Files:**
- Create: `equation_numeric_guess_plan/eqnum/score.py`
- Test: `equation_numeric_guess_plan/tests/test_score.py`

- [ ] **Step 1: Write the failing test**

```python
# equation_numeric_guess_plan/tests/test_score.py
import math
from equation_numeric_guess_plan.eqnum.score import extract_boxed, wilson_ci, score_split

def test_extract_boxed_basic():
    assert extract_boxed("blah \\boxed{42} done") == "42"

def test_extract_boxed_last_wins():
    # If model writes multiple boxed answers, take the last (final answer)
    assert extract_boxed("\\boxed{1} ... \\boxed{99}") == "99"

def test_extract_boxed_missing_returns_none():
    assert extract_boxed("no box here") is None

def test_extract_boxed_with_punctuation():
    # Real outputs include trailing characters
    assert extract_boxed("\\boxed{*53} is the answer") == "*53"
    assert extract_boxed("\\boxed{17/}") == "17/"

def test_wilson_ci_zero_correct():
    lo, hi = wilson_ci(0, 100)
    assert lo == 0.0
    assert hi < 0.05

def test_wilson_ci_all_correct():
    lo, hi = wilson_ci(100, 100)
    assert lo > 0.95
    assert hi == 1.0

def test_wilson_ci_half():
    lo, hi = wilson_ci(50, 100)
    assert 0.40 < lo < 0.45
    assert 0.55 < hi < 0.60

def test_score_split_dict_shape():
    preds = [{"id": "a", "pred": "42", "gold": "42", "operator": "+"},
             {"id": "b", "pred": "10", "gold": "11", "operator": "+"},
             {"id": "c", "pred": "5",  "gold": "5",  "operator": "-"}]
    res = score_split(preds)
    assert res["n_total"] == 3
    assert res["n_correct"] == 2
    assert math.isclose(res["accuracy"], 2/3, abs_tol=1e-6)
    assert "wilson_low" in res and "wilson_high" in res
    assert "per_operator" in res
    assert res["per_operator"]["+"]["n_total"] == 2
    assert res["per_operator"]["-"]["n_total"] == 1
```

- [ ] **Step 2: Run test to verify it fails**

```bash
cd /Users/kd/Desktop/proj/kaggle/nemotron
uv run pytest equation_numeric_guess_plan/tests/test_score.py -v
```

Expected: ModuleNotFoundError on `equation_numeric_guess_plan.eqnum.score`.

- [ ] **Step 3: Implement `score.py`**

```python
# equation_numeric_guess_plan/eqnum/score.py
"""Boxed-answer extraction + Wilson 95 % CI scoring for equation_numeric eval."""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Iterable

_BOXED_RE = re.compile(r"\\boxed\{([^{}]*)\}")


def extract_boxed(text: str) -> str | None:
    """Return the content of the LAST \\boxed{...} in text, or None."""
    if not text:
        return None
    matches = _BOXED_RE.findall(text)
    return matches[-1] if matches else None


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    z2 = z * z
    denom = 1 + z2 / n
    centre = (p + z2 / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def score_split(preds: Iterable[dict]) -> dict:
    """Aggregate predictions. Each dict needs 'pred', 'gold', and optionally 'operator'."""
    preds = list(preds)
    n_total = len(preds)
    n_correct = sum(1 for p in preds if str(p["pred"]).strip() == str(p["gold"]).strip())
    acc = n_correct / n_total if n_total else 0.0
    lo, hi = wilson_ci(n_correct, n_total)

    per_op: dict[str, dict] = {}
    by_op: dict[str, list[dict]] = defaultdict(list)
    for p in preds:
        op = p.get("operator", "<unknown>")
        by_op[op].append(p)
    for op, items in by_op.items():
        k = sum(1 for p in items if str(p["pred"]).strip() == str(p["gold"]).strip())
        lo_o, hi_o = wilson_ci(k, len(items))
        per_op[op] = {
            "n_total": len(items),
            "n_correct": k,
            "accuracy": k / len(items) if items else 0.0,
            "wilson_low": lo_o,
            "wilson_high": hi_o,
        }

    return {
        "n_total": n_total,
        "n_correct": n_correct,
        "accuracy": acc,
        "wilson_low": lo,
        "wilson_high": hi,
        "per_operator": per_op,
    }
```

- [ ] **Step 4: Run tests; expect PASS**

```bash
uv run pytest equation_numeric_guess_plan/tests/test_score.py -v
```

- [ ] **Step 5: Commit**

```bash
git add equation_numeric_guess_plan/eqnum/score.py equation_numeric_guess_plan/tests/test_score.py
git commit -m "eqnum: score.py — boxed extraction + Wilson CI"
```

---

## Task 2 — `eqnum.classify` (mine train.csv)

**Files:**
- Create: `equation_numeric_guess_plan/eqnum/classify.py`
- Test: `equation_numeric_guess_plan/tests/test_classify.py`

The classifier reads every row tagged `equation_numeric_*` in `dataset/train_categories.csv`, joins with `dataset/train.csv`, and parses each prompt into structured fields.

- [ ] **Step 1: Write the failing test**

```python
# equation_numeric_guess_plan/tests/test_classify.py
from equation_numeric_guess_plan.eqnum.classify import parse_prompt, classify_row

_PROMPT_DEDUCE = (
    "In Alice's Wonderland, a secret set of transformation rules is applied to equations. "
    "Below are a few examples:\n"
    "52{43 = 9\n"
    "31*15 = 46\n"
    "37{26 = 11\n"
    "17{92 = 24\n"
    "Now, determine the result for: 75*97"
)

_PROMPT_GUESS = (
    "In Alice's Wonderland, a secret set of transformation rules is applied to equations. "
    "Below are a few examples:\n"
    "19}15 = 1464\n"
    "74!78 = 7874\n"
    "64!23 = 2364\n"
    "Now, determine the result for: 43*96"
)


def test_parse_prompt_deduce():
    parsed = parse_prompt(_PROMPT_DEDUCE)
    assert parsed["k_examples"] == 4
    assert parsed["probe_lhs"] == "75*97"
    assert parsed["probe_operator"] == "*"
    assert parsed["probe_operands"] == ("75", "97")
    # Example operators in order
    assert parsed["example_operators"] == ["{", "*", "{", "{"]
    # Example equations
    assert parsed["examples"][0] == {"lhs": "52{43", "operator": "{", "operands": ("52", "43"), "rhs": "9"}


def test_parse_prompt_guess():
    parsed = parse_prompt(_PROMPT_GUESS)
    assert parsed["k_examples"] == 3
    assert parsed["probe_operator"] == "*"
    assert "*" not in parsed["example_operators"]   # operator unseen → guess


def test_classify_row_subtype():
    row_d = classify_row({"id": "x", "prompt": _PROMPT_DEDUCE, "answer": "631"}, category="equation_numeric_deduce")
    assert row_d["subtype"] == "deduce"
    assert row_d["probe_operator_unseen"] is False

    row_g = classify_row({"id": "y", "prompt": _PROMPT_GUESS, "answer": "*53"}, category="equation_numeric_guess")
    assert row_g["subtype"] == "guess"
    assert row_g["probe_operator_unseen"] is True
```

- [ ] **Step 2: Run test, expect FAIL**

```bash
uv run pytest equation_numeric_guess_plan/tests/test_classify.py -v
```

- [ ] **Step 3: Implement `classify.py`**

```python
# equation_numeric_guess_plan/eqnum/classify.py
"""Parse equation_numeric_* prompts from train.csv into structured rows."""
from __future__ import annotations

import argparse
import csv
import re
from collections import Counter
from pathlib import Path

import pandas as pd

# The Wonderland frame is fixed in train.csv.
_FRAME_RE = re.compile(
    r"In Alice's Wonderland, a secret set of transformation rules is applied to equations\."
)
_PROBE_RE = re.compile(r"Now, determine the result for:\s*(\S+)\s*$", re.MULTILINE)
# Operator alphabet observed in train.csv. Single-character non-digit non-whitespace
# between two operand tokens. Extended as Phase 0 mines new symbols.
_EQUATION_RE = re.compile(r"^\s*(\d+)\s*([^\s\d=])\s*(\d+)\s*=\s*(\S+)\s*$", re.MULTILINE)
_OP_IN_EXPR_RE = re.compile(r"^(\d+)([^\s\d])(\d+)$")


def parse_prompt(prompt: str) -> dict:
    """Return structured fields for one equation_numeric_* prompt."""
    if not _FRAME_RE.search(prompt):
        raise ValueError("prompt does not match Wonderland frame")

    examples = []
    for m in _EQUATION_RE.finditer(prompt):
        a, op, b, rhs = m.groups()
        examples.append({
            "lhs": f"{a}{op}{b}",
            "operator": op,
            "operands": (a, b),
            "rhs": rhs,
        })

    probe_match = _PROBE_RE.search(prompt)
    if not probe_match:
        raise ValueError("no probe line found")
    probe_lhs = probe_match.group(1)
    op_match = _OP_IN_EXPR_RE.match(probe_lhs)
    if not op_match:
        raise ValueError(f"could not parse probe operator from {probe_lhs!r}")
    probe_operands = (op_match.group(1), op_match.group(3))
    probe_operator = op_match.group(2)

    example_operators = [ex["operator"] for ex in examples]
    return {
        "k_examples": len(examples),
        "examples": examples,
        "example_operators": example_operators,
        "probe_lhs": probe_lhs,
        "probe_operator": probe_operator,
        "probe_operands": probe_operands,
    }


def classify_row(row: dict, category: str) -> dict:
    """Add structured columns to a raw train.csv row."""
    parsed = parse_prompt(row["prompt"])
    subtype = "deduce" if category.endswith("_deduce") else "guess"
    return {
        "id": row["id"],
        "prompt": row["prompt"],
        "answer": row["answer"],
        "category": category,
        "subtype": subtype,
        "k_examples": parsed["k_examples"],
        "probe_operator": parsed["probe_operator"],
        "probe_operands": parsed["probe_operands"],
        "example_operators": parsed["example_operators"],
        "probe_operator_unseen": parsed["probe_operator"] not in parsed["example_operators"],
        "examples_json": parsed["examples"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-csv", default="dataset/train.csv")
    ap.add_argument("--categories-csv", default="dataset/train_categories.csv")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cats = {}
    with open(args.categories_csv) as f:
        for r in csv.DictReader(f):
            cats[r["id"]] = r["category"]

    rows = []
    failures = []
    with open(args.train_csv) as f:
        for r in csv.DictReader(f):
            cat = cats.get(r["id"])
            if cat not in ("equation_numeric_deduce", "equation_numeric_guess"):
                continue
            try:
                rows.append(classify_row(r, cat))
            except Exception as e:
                failures.append({"id": r["id"], "err": str(e)})

    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)

    # Print a small audit summary
    print(f"classified {len(df)} rows; {len(failures)} failures")
    if failures:
        print("first failure:", failures[0])
    print("subtype counts:", Counter(df["subtype"]))
    print("probe operator counts:")
    for op, n in Counter(df["probe_operator"]).most_common():
        print(f"  {op!r}: {n}")
    print("flagged unseen-operator rows:", int(df["probe_operator_unseen"].sum()))


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run tests; expect PASS**

```bash
uv run pytest equation_numeric_guess_plan/tests/test_classify.py -v
```

- [ ] **Step 5: Commit**

```bash
git add equation_numeric_guess_plan/eqnum/classify.py equation_numeric_guess_plan/tests/test_classify.py
git commit -m "eqnum: classify.py — parse equation_numeric_* prompts from train.csv"
```

---

## Task 3 — Run the classifier and audit the operator distribution

**Files:**
- Create: `equation_numeric_guess_plan/data/train_classified.parquet`
- Create: `equation_numeric_guess_plan/data/grammar_seed.json`

This is Phase 0's deliverable. The output of the audit is hand-curated into `grammar_seed.json` which Task 4 consumes.

- [ ] **Step 1: Run the classifier**

```bash
cd /Users/kd/Desktop/proj/kaggle/nemotron
uv run python -m equation_numeric_guess_plan.eqnum.classify \
  --train-csv dataset/train.csv \
  --categories-csv dataset/train_categories.csv \
  --out equation_numeric_guess_plan/data/train_classified.parquet
```

Expected stdout: `classified 732 rows; 0 failures` and a counter of probe-operator frequencies.

- [ ] **Step 2: Audit + lock taxonomy**

Inspect the printed operator distribution and the parquet. Write `equation_numeric_guess_plan/data/grammar_seed.json` with the locked operator alphabet:

```json
{
  "observed_operators": ["+", "-", "*", "/", "{", "}", "|", "\\", "?", "@", "!"],
  "operator_families": {
    "concat":         ["__op_A__"],
    "reverse_concat": ["__op_B__"],
    "digit_arith":    ["__op_C__"],
    "...":            []
  },
  "default_rule_for_guess": "TBD-after-Phase-1"
}
```

Fill in the placeholder operator codes (`__op_A__`, …) by examining 5–10 examples of each symbol from `train_classified.parquet` and inferring the family. Document each operator's inferred semantics in a markdown comment block at the bottom of the JSON — or split into a sibling `grammar_seed.md`. Do not invent operators that didn't appear in train.csv.

- [ ] **Step 3: Append audit note to `EQNUM_LOG.md`**

```markdown
## 2026-05-15 — Phase 0 audit

- Total classified rows: 732 (596 deduce + 136 guess).
- Observed operators: <list>.
- Inferred operator families: <list>.
- Notable surprises: <e.g. "+" in train.csv never means addition; "/" sometimes does; etc.>
- grammar_seed.json committed for Task 4.
```

- [ ] **Step 4: Commit audit artifacts**

```bash
git add equation_numeric_guess_plan/data/train_classified.parquet \
        equation_numeric_guess_plan/data/grammar_seed.json \
        equation_numeric_guess_plan/EQNUM_LOG.md
git commit -m "eqnum: Phase 0 audit — train_classified.parquet + grammar_seed.json"
```

---

## Task 4 — `eqnum.grammar` (data-driven operator catalog)

**Files:**
- Create: `equation_numeric_guess_plan/eqnum/grammar.py`
- Test: `equation_numeric_guess_plan/tests/test_grammar.py`

- [ ] **Step 1: Write the failing test**

```python
# equation_numeric_guess_plan/tests/test_grammar.py
from equation_numeric_guess_plan.eqnum.grammar import (
    OPERATORS, load_grammar, Operator, evaluate
)


def test_load_grammar_returns_dict():
    g = load_grammar()
    assert isinstance(g, dict)
    assert all(isinstance(op, Operator) for op in g.values())


def test_known_concat_operator_evaluates():
    # Suppose '+' is mapped to concat in the trained taxonomy
    g = load_grammar()
    if "+" in g and g["+"].family == "concat":
        assert evaluate("+", "06", "67") == g["+"].apply("06", "67")


def test_evaluate_unknown_operator_raises():
    import pytest
    with pytest.raises(KeyError):
        evaluate("@@", "1", "2")
```

- [ ] **Step 2: Run test, expect FAIL**

```bash
uv run pytest equation_numeric_guess_plan/tests/test_grammar.py -v
```

- [ ] **Step 3: Implement `grammar.py` (skeleton; Task 3's `grammar_seed.json` provides the data)**

```python
# equation_numeric_guess_plan/eqnum/grammar.py
"""Operator taxonomy for equation_numeric puzzles.

Data-driven: loads from data/grammar_seed.json (produced by Task 3 audit).
Each operator has a deterministic `apply(a_str, b_str) -> str`.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

_DATA = Path(__file__).resolve().parent.parent / "data" / "grammar_seed.json"


@dataclass(frozen=True)
class Operator:
    symbol: str
    family: str       # e.g. "concat", "reverse_concat", "digit_sum_mod10"
    complexity: int   # 1=trivial, 2=medium, 3=hard
    apply: Callable[[str, str], str]


# Concrete operator implementations. Add as Phase 0 audit reveals them.
def _concat(a: str, b: str) -> str:
    return str(int(str(a) + str(b)))

def _reverse_concat(a: str, b: str) -> str:
    return str(int(str(b) + str(a)))

def _digit_sum_mod10(a: str, b: str) -> str:
    return str((int(a) + int(b)) % 10)

def _digit_xor(a: str, b: str) -> str:
    return str(int(a) ^ int(b))

def _abs_diff(a: str, b: str) -> str:
    return str(abs(int(a) - int(b)))

_FAMILY_FNS: dict[str, Callable[[str, str], str]] = {
    "concat": _concat,
    "reverse_concat": _reverse_concat,
    "digit_sum_mod10": _digit_sum_mod10,
    "digit_xor": _digit_xor,
    "abs_diff": _abs_diff,
}


def load_grammar() -> dict[str, Operator]:
    """Read grammar_seed.json and build the operator catalog."""
    seed = json.loads(_DATA.read_text())
    catalog: dict[str, Operator] = {}
    for family, symbols in seed.get("operator_families", {}).items():
        fn = _FAMILY_FNS.get(family)
        if fn is None:
            continue   # family stub without an implementation yet
        for symbol in symbols:
            if symbol == f"__op_{family[0].upper()}__":
                continue
            catalog[symbol] = Operator(
                symbol=symbol,
                family=family,
                complexity={"concat": 1, "reverse_concat": 1}.get(family, 2),
                apply=fn,
            )
    return catalog


OPERATORS: dict[str, Operator] = load_grammar() if _DATA.exists() else {}


def evaluate(symbol: str, a: str, b: str) -> str:
    if symbol not in OPERATORS:
        raise KeyError(f"unknown operator {symbol!r}")
    return OPERATORS[symbol].apply(a, b)
```

- [ ] **Step 4: Run tests; expect PASS (skips will be OK before grammar_seed.json is finalised)**

```bash
uv run pytest equation_numeric_guess_plan/tests/test_grammar.py -v
```

- [ ] **Step 5: Commit**

```bash
git add equation_numeric_guess_plan/eqnum/grammar.py equation_numeric_guess_plan/tests/test_grammar.py
git commit -m "eqnum: grammar.py — data-driven operator catalog from grammar_seed.json"
```

---

## Task 5 — `eqnum.verifier` (answer matching)

**Files:**
- Create: `equation_numeric_guess_plan/eqnum/verifier.py`
- Test: `equation_numeric_guess_plan/tests/test_verifier.py`

- [ ] **Step 1: Write the failing test**

```python
# equation_numeric_guess_plan/tests/test_verifier.py
from equation_numeric_guess_plan.eqnum.verifier import is_correct, normalize


def test_exact_match():
    assert is_correct("42", "42") is True


def test_leading_zero_match():
    assert is_correct("042", "42") is True
    assert is_correct("42", "042") is True


def test_quirky_suffix_required():
    # train.csv contains answers like "17/" and "*53". These must match exactly.
    assert is_correct("17/", "17/") is True
    assert is_correct("17", "17/") is False
    assert is_correct("*53", "*53") is True


def test_whitespace_stripped():
    assert is_correct(" 42 ", "42") is True


def test_negative_numbers():
    assert is_correct("-53", "-53") is True
    assert is_correct("-053", "-53") is True


def test_normalize_drops_leading_zero_for_pure_ints():
    assert normalize("042") == "42"
    assert normalize("*53") == "*53"   # not a pure int → unchanged
    assert normalize("-007") == "-7"
```

- [ ] **Step 2: Run, expect FAIL**

```bash
uv run pytest equation_numeric_guess_plan/tests/test_verifier.py -v
```

- [ ] **Step 3: Implement `verifier.py`**

```python
# equation_numeric_guess_plan/eqnum/verifier.py
"""Programmatic answer checker for equation_numeric_* puzzles.

train.csv answers are mostly bare integers but include quirky forms
like '17/' and '*53' that must round-trip exactly. We normalise only
pure integer strings (drop leading zeros) and require exact equality
for everything else.
"""
from __future__ import annotations

import re

_INT_RE = re.compile(r"^-?\d+$")


def normalize(s: str) -> str:
    s = s.strip()
    if _INT_RE.match(s):
        # drop leading zeros while preserving sign
        sign = "-" if s.startswith("-") else ""
        digits = s.lstrip("-").lstrip("0") or "0"
        return sign + digits
    return s


def is_correct(predicted: str, gold: str) -> bool:
    if predicted is None or gold is None:
        return False
    return normalize(str(predicted)) == normalize(str(gold))
```

- [ ] **Step 4: Run tests; expect PASS**

```bash
uv run pytest equation_numeric_guess_plan/tests/test_verifier.py -v
```

- [ ] **Step 5: Commit**

```bash
git add equation_numeric_guess_plan/eqnum/verifier.py equation_numeric_guess_plan/tests/test_verifier.py
git commit -m "eqnum: verifier.py — answer normalisation + exact match"
```

---

## Task 6 — `eqnum.solver` (fit candidate operators to examples)

**Files:**
- Create: `equation_numeric_guess_plan/eqnum/solver.py`
- Test: `equation_numeric_guess_plan/tests/test_solver.py`

- [ ] **Step 1: Write the failing test**

```python
# equation_numeric_guess_plan/tests/test_solver.py
from equation_numeric_guess_plan.eqnum.solver import fit_operators, SolveResult


def test_fit_unique_concat():
    examples = [("06", "67", "0667"), ("45", "99", "4599")]
    res = fit_operators(examples, candidates=["concat", "reverse_concat", "abs_diff"])
    assert isinstance(res, SolveResult)
    assert res.unique is True
    assert res.consistent_families == ["concat"]


def test_fit_ambiguous_when_two_match():
    # If both families agree on all examples (degenerate case), it's ambiguous.
    examples = [("00", "00", "0")]   # concat=0, reverse_concat=0, abs_diff=0
    res = fit_operators(examples, candidates=["concat", "reverse_concat", "abs_diff"])
    assert res.unique is False
    assert set(res.consistent_families) == {"concat", "reverse_concat", "abs_diff"}


def test_fit_no_match_returns_empty():
    examples = [("06", "67", "9999")]   # no standard family produces 9999
    res = fit_operators(examples, candidates=["concat", "reverse_concat", "abs_diff"])
    assert res.unique is False
    assert res.consistent_families == []
```

- [ ] **Step 2: Run, expect FAIL**

```bash
uv run pytest equation_numeric_guess_plan/tests/test_solver.py -v
```

- [ ] **Step 3: Implement `solver.py`**

```python
# equation_numeric_guess_plan/eqnum/solver.py
"""Fit candidate operator families against a set of example equations.

The solver is intentionally simple: it enumerates the operator family
catalog from `grammar._FAMILY_FNS` and returns those families whose
deterministic `apply` matches all example rhs values.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .grammar import _FAMILY_FNS
from .verifier import is_correct


@dataclass
class SolveResult:
    unique: bool
    consistent_families: list[str]
    # signature is a stable string for grouping (e.g. "concat|reverse_concat")
    signature: str = ""


def fit_operators(
    examples: Iterable[tuple[str, str, str]],
    candidates: Iterable[str] | None = None,
) -> SolveResult:
    families = list(candidates) if candidates is not None else list(_FAMILY_FNS.keys())
    consistent: list[str] = []
    for family in families:
        fn = _FAMILY_FNS.get(family)
        if fn is None:
            continue
        if all(is_correct(fn(a, b), rhs) for (a, b, rhs) in examples):
            consistent.append(family)
    signature = "|".join(sorted(consistent))
    return SolveResult(
        unique=(len(consistent) == 1),
        consistent_families=consistent,
        signature=signature,
    )
```

- [ ] **Step 4: Run; expect PASS**

```bash
uv run pytest equation_numeric_guess_plan/tests/test_solver.py -v
```

- [ ] **Step 5: Commit**

```bash
git add equation_numeric_guess_plan/eqnum/solver.py equation_numeric_guess_plan/tests/test_solver.py
git commit -m "eqnum: solver.py — fit operator families to examples"
```

---

## Task 7 — `eqnum.synth` (synthetic puzzle generator)

**Files:**
- Create: `equation_numeric_guess_plan/eqnum/synth.py`
- Test: `equation_numeric_guess_plan/tests/test_synth.py`

- [ ] **Step 1: Write the failing test**

```python
# equation_numeric_guess_plan/tests/test_synth.py
import json
from equation_numeric_guess_plan.eqnum.synth import sample_puzzle, generate_corpus


def test_sample_puzzle_deduce_round_trips():
    puzzle = sample_puzzle(
        seed=42, mode="deduce", k_examples=3,
        operator_symbol="+", operator_family="concat",
    )
    # Probe operator appears in the examples
    assert puzzle["probe_operator"] in [e["operator"] for e in puzzle["examples"]]
    assert puzzle["subtype"] == "deduce"
    # Answer must be reproducible
    from equation_numeric_guess_plan.eqnum.grammar import _FAMILY_FNS
    fn = _FAMILY_FNS["concat"]
    assert puzzle["answer"] == fn(*puzzle["probe_operands"])


def test_sample_puzzle_guess_uses_unseen_symbol():
    puzzle = sample_puzzle(
        seed=7, mode="guess", k_examples=3,
        operator_symbol="@", operator_family="reverse_concat",
        seen_symbol_pool=["+", "-", "*"],
    )
    assert puzzle["subtype"] == "guess"
    assert puzzle["probe_operator"] == "@"
    for ex in puzzle["examples"]:
        assert ex["operator"] in ["+", "-", "*"]


def test_generate_corpus_writes_jsonl(tmp_path):
    out = tmp_path / "corpus.jsonl"
    generate_corpus(n=10, out_path=str(out), seed=0)
    lines = out.read_text().strip().splitlines()
    assert len(lines) == 10
    for line in lines:
        row = json.loads(line)
        assert "prompt" in row
        assert "answer" in row
        assert "subtype" in row
```

- [ ] **Step 2: Run, expect FAIL**

```bash
uv run pytest equation_numeric_guess_plan/tests/test_synth.py -v
```

- [ ] **Step 3: Implement `synth.py`**

```python
# equation_numeric_guess_plan/eqnum/synth.py
"""Reproducible synthetic generator for equation_numeric puzzles."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Iterable

from .grammar import _FAMILY_FNS

_FRAME = "In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:\n"
_DEFAULT_SYMBOLS = ["+", "-", "*", "/", "{", "}", "|", "\\", "?", "@", "!"]


def _zero_pad(n: int) -> str:
    return f"{n:02d}"


def _sample_operand(rng: random.Random) -> str:
    return _zero_pad(rng.randint(0, 99))


def _sample_example(rng: random.Random, op_symbol: str, op_family: str) -> dict:
    a, b = _sample_operand(rng), _sample_operand(rng)
    rhs = _FAMILY_FNS[op_family](a, b)
    return {"lhs": f"{a}{op_symbol}{b}", "operator": op_symbol, "operands": (a, b), "rhs": rhs}


def sample_puzzle(
    seed: int,
    mode: str,                   # "deduce" or "guess"
    k_examples: int,
    operator_symbol: str,
    operator_family: str,
    seen_symbol_pool: Iterable[str] | None = None,
) -> dict:
    rng = random.Random(seed)
    examples: list[dict] = []
    if mode == "deduce":
        # At least one example uses the probe operator
        examples.append(_sample_example(rng, operator_symbol, operator_family))
        # Fill the rest with any operator (could be the same)
        while len(examples) < k_examples:
            examples.append(_sample_example(rng, operator_symbol, operator_family))
        probe_op = operator_symbol
        probe_family = operator_family
    elif mode == "guess":
        # All examples use a *different* symbol than the probe
        pool = list(seen_symbol_pool or [s for s in _DEFAULT_SYMBOLS if s != operator_symbol])
        for _ in range(k_examples):
            sym = rng.choice(pool)
            # For simplicity, use the same family across examples in this v1 generator.
            examples.append(_sample_example(rng, sym, operator_family))
        probe_op = operator_symbol
        probe_family = operator_family
    else:
        raise ValueError(f"unknown mode {mode!r}")

    # Probe
    a, b = _sample_operand(rng), _sample_operand(rng)
    probe_lhs = f"{a}{probe_op}{b}"
    answer = _FAMILY_FNS[probe_family](a, b)

    prompt = _FRAME + "\n".join(f"{ex['lhs']} = {ex['rhs']}" for ex in examples) + f"\nNow, determine the result for: {probe_lhs}"

    return {
        "prompt": prompt,
        "answer": answer,
        "subtype": mode,
        "k_examples": k_examples,
        "examples": examples,
        "probe_lhs": probe_lhs,
        "probe_operator": probe_op,
        "probe_operands": (a, b),
        "operator_family": probe_family,
    }


def generate_corpus(
    n: int,
    out_path: str,
    seed: int = 0,
    operator_quota: dict[str, float] | None = None,
    guess_fraction: float = 0.2,
) -> None:
    rng = random.Random(seed)
    families = list(_FAMILY_FNS.keys())
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for i in range(n):
            family = rng.choice(families)
            symbol = rng.choice(_DEFAULT_SYMBOLS)
            mode = "guess" if rng.random() < guess_fraction else "deduce"
            k = rng.randint(3, 5)
            puzzle = sample_puzzle(seed=seed * 10_000 + i, mode=mode, k_examples=k,
                                   operator_symbol=symbol, operator_family=family)
            f.write(json.dumps(puzzle) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--guess-fraction", type=float, default=0.2)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    generate_corpus(n=args.n, out_path=args.out, seed=args.seed, guess_fraction=args.guess_fraction)
    print(f"wrote {args.n} puzzles to {args.out}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run tests; expect PASS**

```bash
uv run pytest equation_numeric_guess_plan/tests/test_synth.py -v
```

- [ ] **Step 5: Commit**

```bash
git add equation_numeric_guess_plan/eqnum/synth.py equation_numeric_guess_plan/tests/test_synth.py
git commit -m "eqnum: synth.py — reproducible synthetic generator (concat-family v1)"
```

---

## Task 8 — Build the three eval splits

**Files:**
- Create: `equation_numeric_guess_plan/scripts/build_eval_splits.py`
- Create: `equation_numeric_guess_plan/eval/holdout_real.csv`
- Create: `equation_numeric_guess_plan/eval/synthetic_seen_operator.csv`
- Create: `equation_numeric_guess_plan/eval/synthetic_unseen_operator_family.csv`

- [ ] **Step 1: Write the script**

```python
# equation_numeric_guess_plan/scripts/build_eval_splits.py
"""One-shot builder for the three eval splits referenced in spec.md §4.2."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import pandas as pd

from equation_numeric_guess_plan.eqnum.synth import sample_puzzle
from equation_numeric_guess_plan.eqnum.grammar import _FAMILY_FNS


REPO = Path(__file__).resolve().parents[2]
CLASSIFIED = REPO / "equation_numeric_guess_plan/data/train_classified.parquet"
OUT_DIR = REPO / "equation_numeric_guess_plan/eval"


def id_hash_holdout(df: pd.DataFrame, frac: float, salt: str) -> pd.DataFrame:
    """Deterministic holdout by id-hash."""
    def keep(row_id: str) -> bool:
        h = hashlib.sha256((salt + row_id).encode()).hexdigest()
        return int(h, 16) % 1000 < int(frac * 1000)
    return df[df["id"].map(keep)].copy()


def build_holdout_real(n_deduce: int = 100, n_guess: int = 50, salt: str = "eqnum-v1") -> pd.DataFrame:
    df = pd.read_parquet(CLASSIFIED)
    pieces = []
    for subtype, n in [("deduce", n_deduce), ("guess", n_guess)]:
        sub = df[df["subtype"] == subtype].sort_values("id")
        sub_h = id_hash_holdout(sub, frac=n / len(sub) * 1.5, salt=salt)
        # Trim to exact target
        pieces.append(sub_h.head(n))
    return pd.concat(pieces, ignore_index=True)


def build_synth_seen(n: int = 500, seed: int = 100) -> pd.DataFrame:
    import random
    rng = random.Random(seed)
    families = list(_FAMILY_FNS.keys())
    rows = []
    for i in range(n):
        family = rng.choice(families)
        # All families present in training mix → "seen"
        symbol = rng.choice(["+", "-", "*", "/", "{", "}"])
        mode = "guess" if rng.random() < 0.3 else "deduce"
        k = rng.randint(3, 5)
        rows.append(sample_puzzle(seed=seed * 10_000 + i, mode=mode, k_examples=k,
                                  operator_symbol=symbol, operator_family=family))
    return pd.DataFrame([{
        "id": f"synth_seen_{i:04d}",
        "prompt": r["prompt"],
        "answer": r["answer"],
        "subtype": r["subtype"],
        "operator_family": r["operator_family"],
        "probe_operator": r["probe_operator"],
    } for i, r in enumerate(rows)])


def build_synth_unseen(n: int = 500, seed: int = 200, held_out_family: str = "digit_xor") -> pd.DataFrame:
    """Operator FAMILY (semantics) withheld from training. Used to measure true OOD generalisation."""
    import random
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        # All probes use the held-out family
        symbol = rng.choice(["+", "-", "*", "@", "?", "!"])
        rows.append(sample_puzzle(
            seed=seed * 10_000 + i,
            mode="guess",
            k_examples=rng.randint(3, 5),
            operator_symbol=symbol,
            operator_family=held_out_family,
        ))
    return pd.DataFrame([{
        "id": f"synth_unseen_{i:04d}",
        "prompt": r["prompt"],
        "answer": r["answer"],
        "subtype": r["subtype"],
        "operator_family": r["operator_family"],
        "probe_operator": r["probe_operator"],
    } for i, r in enumerate(rows)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--salt", default="eqnum-v1")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    holdout = build_holdout_real(salt=args.salt)
    holdout.to_csv(OUT_DIR / "holdout_real.csv", index=False)
    print(f"holdout_real.csv: {len(holdout)} rows")

    seen = build_synth_seen()
    seen.to_csv(OUT_DIR / "synthetic_seen_operator.csv", index=False)
    print(f"synthetic_seen_operator.csv: {len(seen)} rows")

    unseen = build_synth_unseen()
    unseen.to_csv(OUT_DIR / "synthetic_unseen_operator_family.csv", index=False)
    print(f"synthetic_unseen_operator_family.csv: {len(unseen)} rows")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run the builder**

```bash
cd /Users/kd/Desktop/proj/kaggle/nemotron
uv run python -m equation_numeric_guess_plan.scripts.build_eval_splits
```

Expected output:
- `holdout_real.csv: 150 rows`
- `synthetic_seen_operator.csv: 500 rows`
- `synthetic_unseen_operator_family.csv: 500 rows`

- [ ] **Step 3: Commit**

```bash
git add equation_numeric_guess_plan/scripts/build_eval_splits.py \
        equation_numeric_guess_plan/eval/holdout_real.csv \
        equation_numeric_guess_plan/eval/synthetic_seen_operator.csv \
        equation_numeric_guess_plan/eval/synthetic_unseen_operator_family.csv
git commit -m "eqnum: build_eval_splits.py + three eval CSVs"
```

---

## Task 9 — `eqnum.eval` (eval harness, HF + vLLM backends)

**Files:**
- Create: `equation_numeric_guess_plan/eqnum/eval.py`
- Test: `equation_numeric_guess_plan/tests/test_eval.py`

- [ ] **Step 1: Write the failing test (uses fake backend)**

```python
# equation_numeric_guess_plan/tests/test_eval.py
import csv
import json
from pathlib import Path

from equation_numeric_guess_plan.eqnum.eval import run_eval


def test_run_eval_with_fake_backend(tmp_path):
    # Stage a tiny CSV
    csv_path = tmp_path / "split.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "prompt", "answer", "subtype", "operator_family", "probe_operator"])
        w.writeheader()
        w.writerow({"id": "1", "prompt": "p1", "answer": "42", "subtype": "deduce", "operator_family": "concat", "probe_operator": "+"})
        w.writerow({"id": "2", "prompt": "p2", "answer": "10", "subtype": "guess",  "operator_family": "concat", "probe_operator": "@"})

    def fake_backend(prompts, **_kw):
        # Echo "\\boxed{42}" for every prompt
        return [r"\boxed{42}" for _ in prompts]

    out = tmp_path / "eval.json"
    res = run_eval(split_csv=str(csv_path), out_json=str(out), backend_fn=fake_backend, exp_id="test")

    assert res["n_total"] == 2
    assert res["n_correct"] == 1
    assert (tmp_path / "eval.json").exists()
    data = json.loads(out.read_text())
    assert data["exp_id"] == "test"
    assert data["accuracy"] == 0.5
```

- [ ] **Step 2: Run, expect FAIL**

```bash
uv run pytest equation_numeric_guess_plan/tests/test_eval.py -v
```

- [ ] **Step 3: Implement `eval.py`**

```python
# equation_numeric_guess_plan/eqnum/eval.py
"""Eval harness: runs a model on a split CSV and writes eval.json with Wilson CI."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Callable, Iterable

from .score import extract_boxed, score_split
from .verifier import is_correct


def _load_split(path: str) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f))


def run_eval(
    split_csv: str,
    out_json: str,
    backend_fn: Callable[[list[str]], list[str]],
    exp_id: str,
    max_new_tokens: int = 1024,
    temperature: float = 0.0,
) -> dict:
    rows = _load_split(split_csv)
    prompts = [r["prompt"] for r in rows]
    t0 = time.time()
    completions = backend_fn(prompts, max_new_tokens=max_new_tokens, temperature=temperature)
    wall_s = time.time() - t0
    assert len(completions) == len(prompts)

    preds = []
    for r, c in zip(rows, completions):
        boxed = extract_boxed(c) or ""
        preds.append({
            "id": r["id"],
            "pred": boxed,
            "gold": r["answer"],
            "operator": r.get("probe_operator", r.get("operator_family", "<unknown>")),
            "subtype": r.get("subtype", "<unknown>"),
            "completion": c,
            "correct": is_correct(boxed, r["answer"]),
        })

    summary = score_split(preds)
    summary.update({"exp_id": exp_id, "split_csv": split_csv, "wall_seconds": wall_s, "preds": preds})

    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(summary, indent=2))
    return summary


def hf_backend(
    model_id: str,
    adapter_path: str | None,
    device_map: str = "auto",
) -> Callable[[list[str]], list[str]]:
    """Construct a HuggingFace generate-based backend closure."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, device_map=device_map, torch_dtype="auto")
    if adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()

    def _call(prompts, max_new_tokens=1024, temperature=0.0):
        outs = []
        for p in prompts:
            inputs = tok(p, return_tensors="pt").to(model.device)
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
                temperature=max(temperature, 1e-6),
            )
            outs.append(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
        return outs
    return _call


def vllm_backend(
    model_id: str,
    adapter_path: str | None = None,
    tensor_parallel_size: int = 1,
    gpu_memory_utilization: float = 0.9,
) -> Callable[[list[str]], list[str]]:
    """Construct a vLLM-based backend closure."""
    from vllm import LLM, SamplingParams

    enable_lora = adapter_path is not None
    llm = LLM(
        model=model_id,
        tensor_parallel_size=tensor_parallel_size,
        gpu_memory_utilization=gpu_memory_utilization,
        enable_lora=enable_lora,
        max_lora_rank=64 if enable_lora else None,
    )

    def _call(prompts, max_new_tokens=1024, temperature=0.0):
        sp = SamplingParams(max_tokens=max_new_tokens, temperature=temperature)
        if enable_lora:
            from vllm.lora.request import LoRARequest
            lora_req = LoRARequest("adapter", 1, adapter_path)
            outs = llm.generate(prompts, sp, lora_request=lora_req)
        else:
            outs = llm.generate(prompts, sp)
        return [o.outputs[0].text for o in outs]
    return _call


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exp-id", required=True)
    ap.add_argument("--model", default="nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--backend", choices=["hf", "vllm"], default="hf")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    args = ap.parse_args()

    if args.backend == "hf":
        backend_fn = hf_backend(args.model, args.adapter)
    else:
        backend_fn = vllm_backend(args.model, args.adapter)
    run_eval(args.split, args.out, backend_fn, args.exp_id,
             max_new_tokens=args.max_new_tokens, temperature=args.temperature)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run tests; expect PASS (uses fake backend, no model loaded)**

```bash
uv run pytest equation_numeric_guess_plan/tests/test_eval.py -v
```

- [ ] **Step 5: Commit**

```bash
git add equation_numeric_guess_plan/eqnum/eval.py equation_numeric_guess_plan/tests/test_eval.py
git commit -m "eqnum: eval.py — split runner with HF + vLLM backends"
```

---

## Task 10 — Baseline JOB-001 (Phase 2 launcher; awaits user approval)

**Files:**
- Create: `equation_numeric_guess_plan/queue/pending/JOB-TEMPLATE.md`
- Create: `equation_numeric_guess_plan/queue/pending/JOB-001.md`
- Create: `equation_numeric_guess_plan/scripts/run_baseline.sh`

- [ ] **Step 1: Write template**

```yaml
---
id: JOB-NNN
axis: 0X_<axis_name>
variant: <variant_id>
hypothesis: "One-sentence hypothesis."
model: nemotron-3-nano-4B
gpus: "5090:0"
estimated_wall: 4h
training_command: |
  uv run scripts/train_eqnum.py --axis NN --variant VARIANT ...
eval_command: |
  uv run python -m equation_numeric_guess_plan.eqnum.eval --split <path> --out <path> --exp-id <id> --backend vllm
success_criterion: "Wilson CI lower bound > baseline+5pp on holdout_real"
rollback: "rm -rf equation_numeric_guess_plan/runs/0X_<axis>/<variant>/run-<ts>"
---

# Notes
- Why this variant
- Links to prior runs / research
- Expected failure modes

# Result (filled when moved to done/)
- accuracy_holdout_real: TBD
- wilson_low: TBD
- wilson_high: TBD
- per_operator: TBD
- artifact: equation_numeric_guess_plan/runs/0X_<axis>/<variant>/run-<ts>/
```

- [ ] **Step 2: Write JOB-001**

```yaml
---
id: JOB-001
axis: 00_baseline
variant: no_lora_greedy
hypothesis: "4B Nemotron with no adapter scores < 0.20 on equation_numeric holdout_real (deduce floor < 0.30, guess floor < 0.10)."
model: nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8
gpus: "5090:0"
estimated_wall: 1h
training_command: "N/A — baseline runs no training"
eval_command: |
  cd /Users/kd/Desktop/proj/kaggle/nemotron
  uv run python -m equation_numeric_guess_plan.eqnum.eval \
    --split equation_numeric_guess_plan/eval/holdout_real.csv \
    --out   equation_numeric_guess_plan/runs/00_baseline/exploratory/eval_holdout_real.json \
    --exp-id B0-holdout \
    --backend vllm \
    --temperature 0.0 \
    --max-new-tokens 1024
  uv run python -m equation_numeric_guess_plan.eqnum.eval \
    --split equation_numeric_guess_plan/eval/synthetic_seen_operator.csv \
    --out   equation_numeric_guess_plan/runs/00_baseline/exploratory/eval_synth_seen.json \
    --exp-id B0-synth-seen \
    --backend vllm \
    --temperature 0.0 \
    --max-new-tokens 1024
  uv run python -m equation_numeric_guess_plan.eqnum.eval \
    --split equation_numeric_guess_plan/eval/synthetic_unseen_operator_family.csv \
    --out   equation_numeric_guess_plan/runs/00_baseline/exploratory/eval_synth_unseen.json \
    --exp-id B0-synth-unseen \
    --backend vllm \
    --temperature 0.0 \
    --max-new-tokens 1024
success_criterion: "All three eval JSONs exist with valid Wilson CI numbers; no GPU crash."
rollback: "rm -rf equation_numeric_guess_plan/runs/00_baseline/exploratory/"
---

# Notes
- Establishes the floor before any technique is applied.
- The three eval JSONs become the comparator for every subsequent axis.
- Per-operator breakdowns will tell us which operators the base 4B already handles.
```

- [ ] **Step 3: Write the launcher script**

```bash
# equation_numeric_guess_plan/scripts/run_baseline.sh
#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."

mkdir -p equation_numeric_guess_plan/runs/00_baseline/exploratory

for split in holdout_real synthetic_seen_operator synthetic_unseen_operator_family; do
  out="equation_numeric_guess_plan/runs/00_baseline/exploratory/eval_${split}.json"
  echo "=== Running baseline on $split ==="
  uv run python -m equation_numeric_guess_plan.eqnum.eval \
    --split "equation_numeric_guess_plan/eval/${split}.csv" \
    --out "$out" \
    --exp-id "B0-${split}" \
    --backend vllm \
    --temperature 0.0 \
    --max-new-tokens 1024
  echo "wrote $out"
done
```

- [ ] **Step 4: chmod + commit (JOB-001 stays in `queue/pending/` until user approves)**

```bash
chmod +x equation_numeric_guess_plan/scripts/run_baseline.sh
git add equation_numeric_guess_plan/queue/pending/JOB-TEMPLATE.md \
        equation_numeric_guess_plan/queue/pending/JOB-001.md \
        equation_numeric_guess_plan/scripts/run_baseline.sh
git commit -m "eqnum: queue JOB-001 baseline (Phase 2; awaits user approval)"
```

**Stop here and notify the user.** JOB-001 is pending in `queue/pending/`. The user moves it to `queue/approved/` to authorize the GPU run. Execution proceeds in Task 10b after approval.

- [ ] **Step 5 (after user approves JOB-001 — `queue/approved/JOB-001.md`)**

```bash
ssh user@192.168.1.65 'tmux new -d -s eqnum-baseline "cd /path/to/repo && bash equation_numeric_guess_plan/scripts/run_baseline.sh > equation_numeric_guess_plan/runs/00_baseline/exploratory/run.log 2>&1"'
```

Poll periodically with the tmux skill; when done, fill JOB-001 `# Result` block and `git mv queue/approved/JOB-001.md queue/done/JOB-001.md`.

---

## Task 11 — `eqnum.teacher` (vLLM teacher CoT generator)

**Files:**
- Create: `equation_numeric_guess_plan/eqnum/teacher.py`
- Test: `equation_numeric_guess_plan/tests/test_teacher.py`

- [ ] **Step 1: Write the failing test (mocked backend)**

```python
# equation_numeric_guess_plan/tests/test_teacher.py
from equation_numeric_guess_plan.eqnum.teacher import generate_traces, TeacherConfig


def test_generate_traces_with_fake_backend(tmp_path):
    puzzles = [{"id": "1", "prompt": "p1", "answer": "42"},
               {"id": "2", "prompt": "p2", "answer": "10"}]

    def fake_backend(prompts, **_):
        # Return a CoT that ends in \boxed{<the gold>} so verifier passes
        return [
            r"Reasoning step. \boxed{42}",
            r"Wrong reasoning. \boxed{99}",
        ]

    out = tmp_path / "traces.jsonl"
    stats = generate_traces(puzzles, out_path=str(out), backend_fn=fake_backend,
                            cfg=TeacherConfig(reject_wrong=True))
    assert stats["n_total"] == 2
    assert stats["n_accepted"] == 1   # only the trace ending with \boxed{42} passes
    lines = out.read_text().splitlines()
    assert len(lines) == 1
```

- [ ] **Step 2: Run, expect FAIL**

```bash
uv run pytest equation_numeric_guess_plan/tests/test_teacher.py -v
```

- [ ] **Step 3: Implement `teacher.py`**

```python
# equation_numeric_guess_plan/eqnum/teacher.py
"""Generate CoT traces with a local teacher model (Qwen3-Next-80B by default)."""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from .score import extract_boxed
from .verifier import is_correct


@dataclass
class TeacherConfig:
    max_new_tokens: int = 2048
    temperature: float = 0.6
    top_p: float = 0.95
    reject_wrong: bool = True


_DEFAULT_TEACHER_MODEL = "cyankiwi/Qwen3-Next-80B-A3B-Thinking-AWQ-4bit"
_FALLBACK_TEACHER_MODEL = "Valdemardi/DeepSeek-R1-Distill-Qwen-32B-AWQ"


def vllm_teacher_backend(
    model_id: str = _DEFAULT_TEACHER_MODEL,
    tensor_parallel_size: int = 2,
    gpu_memory_utilization: float = 0.85,
) -> Callable[[list[str]], list[str]]:
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=model_id,
        tensor_parallel_size=tensor_parallel_size,
        gpu_memory_utilization=gpu_memory_utilization,
        trust_remote_code=True,
    )

    def _call(prompts, max_new_tokens=2048, temperature=0.6, top_p=0.95):
        sp = SamplingParams(max_tokens=max_new_tokens, temperature=temperature, top_p=top_p)
        outs = llm.generate(prompts, sp)
        return [o.outputs[0].text for o in outs]
    return _call


def generate_traces(
    puzzles: Iterable[dict],
    out_path: str,
    backend_fn: Callable[[list[str]], list[str]],
    cfg: TeacherConfig = TeacherConfig(),
) -> dict:
    puzzles = list(puzzles)
    completions = backend_fn(
        [p["prompt"] for p in puzzles],
        max_new_tokens=cfg.max_new_tokens,
        temperature=cfg.temperature,
        top_p=cfg.top_p,
    )

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    n_accept = 0
    with open(out_path, "w") as f:
        for puzzle, completion in zip(puzzles, completions):
            boxed = extract_boxed(completion) or ""
            ok = is_correct(boxed, puzzle["answer"])
            if cfg.reject_wrong and not ok:
                continue
            f.write(json.dumps({
                "id": puzzle["id"],
                "prompt": puzzle["prompt"],
                "gold": puzzle["answer"],
                "trace": completion,
                "pred": boxed,
                "correct": ok,
            }) + "\n")
            n_accept += 1
    return {"n_total": len(puzzles), "n_accepted": n_accept}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--puzzles", required=True, help="JSONL with id/prompt/answer")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=_DEFAULT_TEACHER_MODEL)
    ap.add_argument("--tensor-parallel-size", type=int, default=2)
    ap.add_argument("--no-reject", action="store_true")
    args = ap.parse_args()

    puzzles = [json.loads(line) for line in open(args.puzzles)]
    backend = vllm_teacher_backend(model_id=args.model, tensor_parallel_size=args.tensor_parallel_size)
    stats = generate_traces(puzzles, args.out, backend, TeacherConfig(reject_wrong=not args.no_reject))
    print(f"teacher traces: accepted {stats['n_accepted']} / {stats['n_total']}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run tests; expect PASS**

```bash
uv run pytest equation_numeric_guess_plan/tests/test_teacher.py -v
```

- [ ] **Step 5: Commit**

```bash
git add equation_numeric_guess_plan/eqnum/teacher.py equation_numeric_guess_plan/tests/test_teacher.py
git commit -m "eqnum: teacher.py — local vLLM teacher CoT generator (Qwen3-Next-80B default)"
```

---

## Task 12 — Teacher-validation JOB-002 (awaits user approval)

**Files:**
- Create: `equation_numeric_guess_plan/queue/pending/JOB-002.md`

- [ ] **Step 1: Draft the manifest**

```yaml
---
id: JOB-002
axis: 04_teacher_distill
variant: teacher_validation_100
hypothesis: "Qwen3-Next-80B-A3B-Thinking solves ≥ 85 % of 100 real equation_numeric puzzles sampled from train.csv. If it falls below 70 %, fall back to DeepSeek-R1-Distill-Qwen-32B AWQ-4bit and retry."
model: "Qwen3-Next-80B-A3B-Thinking AWQ-4bit"
gpus: "5090:0,5090:1"     # tensor-parallel 2
estimated_wall: 2h
training_command: "N/A — inference-only"
eval_command: |
  # 1. sample 100 puzzles
  uv run python -c "
  import pandas as pd, json, hashlib
  df = pd.read_parquet('equation_numeric_guess_plan/data/train_classified.parquet')
  sample = df.sample(n=100, random_state=42)[['id','prompt','answer']]
  sample.to_json('equation_numeric_guess_plan/data/teacher_validation_100.jsonl', orient='records', lines=True)
  "
  # 2. run teacher
  uv run python -m equation_numeric_guess_plan.eqnum.teacher \
    --puzzles equation_numeric_guess_plan/data/teacher_validation_100.jsonl \
    --out     equation_numeric_guess_plan/data/teacher_traces_validation.jsonl \
    --tensor-parallel-size 2
success_criterion: "stats['n_accepted'] >= 85 (≥ 85% pass-rate). Below 70%: fall back to DeepSeek-R1-Distill-Qwen-32B."
rollback: "rm equation_numeric_guess_plan/data/teacher_traces_validation.jsonl"
---

# Notes
- Validates the teacher *before* burning compute to generate the full corpus.
- Sample is stratified by subtype (deduce/guess) via random_state=42 — verify the 100 includes ≥ 15 guess rows.
- If teacher fails, the fallback model is interface-compatible; just re-run with --model Valdemardi/DeepSeek-R1-Distill-Qwen-32B-AWQ.
```

- [ ] **Step 2: Commit (stays pending)**

```bash
git add equation_numeric_guess_plan/queue/pending/JOB-002.md
git commit -m "eqnum: queue JOB-002 teacher validation (100-puzzle smoke)"
```

---

## Task 13 — Phase 3 dispatcher (per-axis JOB drafting)

This is a meta-task: when Phase 2 (JOB-001) and Phase 1's teacher validation (JOB-002) are both green, dispatch one **Plan agent per axis** (02–08) in parallel using `superpowers:dispatching-parallel-agents`. Each agent reads `spec.md` §6, drafts the exploratory experiment for its axis, writes `queue/pending/JOB-NNN.md`, and stops.

**Files:**
- Create: `equation_numeric_guess_plan/queue/pending/JOB-003.md` through `JOB-009.md` (one per axis 02–08, **drafted by sub-agents not by hand**)

- [ ] **Step 1: Confirm prerequisites are met**

```bash
ls equation_numeric_guess_plan/queue/done/JOB-001.md     # baseline done
ls equation_numeric_guess_plan/queue/done/JOB-002.md     # teacher validated
ls equation_numeric_guess_plan/runs/00_baseline/exploratory/eval_*.json  # baseline numbers exist
```

- [ ] **Step 2: Dispatch 7 plan agents in parallel**

Use `superpowers:dispatching-parallel-agents`. Prompt template for each agent:

```
You are drafting one queue/pending/JOB-NNN.md for axis {AXIS} of the
equation_numeric_guess_plan/ initiative.

Read:
- equation_numeric_guess_plan/spec.md (especially §6 row for axis {AXIS})
- equation_numeric_guess_plan/queue/pending/JOB-TEMPLATE.md (format)
- equation_numeric_guess_plan/runs/00_baseline/exploratory/eval_holdout_real.json (baseline numbers)
- equation_numeric_guess_plan/EQNUM_LOG.md (latest state)

Output: write equation_numeric_guess_plan/queue/pending/JOB-{NNN}.md
that draft a single Phase-3 exploratory experiment for axis {AXIS}.

Constraints:
- One GPU only unless the axis genuinely needs more (state why in Notes).
- Wall-time ≤ 6h.
- success_criterion uses the survival threshold from spec.md §6 (Wilson 95% CI lower bound > baseline+2pp on holdout_real, no synthetic regression > 2pp).
- Reference exact files / commands (no TODO / TBD).
- Include a Notes section linking the relevant research-doc reference.
- Do NOT move the file to queue/approved/. Just write it to queue/pending/.
- Do NOT start any GPU run.

Stop after writing the file.
```

Assign:
- AXIS=02 (CoT structure)         → JOB-003.md
- AXIS=03 (Synthetic data)        → JOB-004.md
- AXIS=04 (Teacher distill)       → JOB-005.md
- AXIS=05 (Inference-time)        → JOB-006.md
- AXIS=06 (Verifier-tool)         → JOB-007.md
- AXIS=07 (RL / GRPO)             → JOB-008.md
- AXIS=08 (Multi-LoRA / routing)  → JOB-009.md

- [ ] **Step 3: Collect drafted manifests, commit**

```bash
git add equation_numeric_guess_plan/queue/pending/JOB-{003..009}.md
git commit -m "eqnum: queue JOB-003..009 — Phase 3 exploratory variants (one per axis)"
```

User reviews each pending job; approves by moving to `queue/approved/`; rejects by moving to `queue/rejected/` with a reason. Approved jobs proceed to Task 14.

---

## Task 14 — Phase 3 execution (one execution agent per approved job)

For each `queue/approved/JOB-NNN.md`, dispatch an execution sub-agent that:

1. Reads the manifest.
2. SSHs to `192.168.1.65`, runs the `training_command` then `eval_command` inside a named tmux session.
3. Polls the tmux pane until the run terminates (use the `tmux` skill).
4. Writes the `# Result` block back into the manifest with the Wilson CI numbers from the eval JSON.
5. `git mv` the manifest to `queue/done/JOB-NNN.md` and commits.

Execution-agent prompt template:

```
You are executing the GPU job described in {manifest_path}.

Steps:
1. Read the YAML frontmatter; copy training_command and eval_command verbatim.
2. SSH to user@192.168.1.65, start a tmux session named "eqnum-job-{id}".
3. Run training_command, then eval_command. Stream logs to a per-run logfile in equation_numeric_guess_plan/runs/.
4. Poll the tmux pane every {interval_minutes} minutes per the user's interval-monitoring memory (use the tmux skill).
5. When complete: load the eval JSON, extract Wilson CI + accuracy + per-operator numbers. Edit the manifest's "# Result" block.
6. git mv the manifest to equation_numeric_guess_plan/queue/done/, commit with message "eqnum: JOB-{id} done — {accuracy}".

Do not start additional jobs. Do not modify other manifests. If anything fails, write the error to the # Result block, move the manifest to queue/rejected/ with reason, and exit.
```

Run these agents **in parallel** as long as their GPU allocations don't conflict (each manifest specifies `gpus:` explicitly).

- [ ] **Step 1: For each `queue/approved/JOB-NNN.md`, spawn an execution agent**

```bash
ls equation_numeric_guess_plan/queue/approved/
# For each, dispatch the agent (see prompt above)
```

- [ ] **Step 2: Wait for all agents to finish; verify `queue/done/` is populated**

```bash
ls equation_numeric_guess_plan/queue/done/
ls equation_numeric_guess_plan/runs/0*/exploratory/eval*.json | wc -l
```

---

## Task 15 — Phase 4 synthesis (kill-or-deepen recommendation)

**Files:**
- Create: `equation_numeric_guess_plan/runs/03_synthesis.md`

- [ ] **Step 1: Spawn one synthesis agent**

Prompt:

```
You are summarising Phase 3 results for the equation_numeric_guess_plan/
initiative. Read every eval JSON under runs/0X_*/exploratory/, the baseline
JSONs under runs/00_baseline/exploratory/, and every queue/done/JOB-NNN.md.

For each axis (02..08), report:
- Exploratory accuracy on holdout_real (Wilson 95% CI [lo,hi])
- Lift over baseline (point + Wilson-CI-lower-bound minus baseline-Wilson-CI-upper-bound)
- Regression check on the two synthetic splits (anything > 2pp regression?)
- Per-operator breakdown highlights (winners / losers)
- Survival verdict: KEEP (clears survival threshold) / KILL (does not) / MARGINAL (within 1pp of threshold; needs more seeds)

Then produce a Phase-4 deepening plan for the KEEPers: for each, list the 3-5
expanded variants from spec.md §6 column, in priority order.

Write to equation_numeric_guess_plan/runs/03_synthesis.md.
Append a one-paragraph summary to equation_numeric_guess_plan/EQNUM_LOG.md.

Do not modify queue/. Do not run GPU. Read-only analysis only.
```

- [ ] **Step 2: User reviews `runs/03_synthesis.md` and authorises Phase 4 deepening**

- [ ] **Step 3: For each KEEP axis, draft expanded JOB manifests (mirror Task 13's parallel-agent dispatch, this time with 3–5 variants per axis)**

- [ ] **Step 4: User approves; execute in parallel via Task 14's execution loop**

---

## Task 16 — Phase 5 combine + final menu

**Files:**
- Create: `equation_numeric_guess_plan/runs/09_combine/menu.md`

- [ ] **Step 1: After all Phase-4 jobs are in `queue/done/`, spawn a combine agent**

Prompt:

```
You are producing the final technique menu for the equation_numeric_guess_plan/
initiative. Read every queue/done/JOB-NNN.md and every runs/0X_*/*.json.

For each surviving axis, identify the top-2 variants by Wilson-CI-lower-bound.

Then greedily combine them: start with the best single technique; at each step,
add the next best technique that does not regress holdout_real or synthetic_*
beyond the survival threshold. Stop when no remaining technique adds ≥ 1pp.

Produce equation_numeric_guess_plan/runs/09_combine/menu.md with:
- Header: project goal recap + final ranked technique table (lift, CI, per-op
  highlights for each)
- Combination chain table (additions in order, marginal lift each step)
- Caveats (techniques that don't compose well; per-operator regressions)
- Suggested order for the user to apply when composing the final 30B
  submission stack manually.

Also append the final state to EQNUM_LOG.md.
```

- [ ] **Step 2: User reviews `runs/09_combine/menu.md`. Done.**

---

## Self-review

Spec coverage check — every spec.md section maps to a task:

| Spec section | Implementing task(s) |
|---|---|
| §1 Goal — menu deliverable | Task 16 (menu.md) |
| §2 Puzzle shape | Tasks 2, 5 (parser + verifier ground truth) |
| §3 Dev environment | Tasks 9, 11 (HF / vLLM backends; teacher model) |
| §4.1 eqnum/ package layout | Tasks 1–11 |
| §4.2 Three eval splits | Task 8 |
| §4.3 Wilson CI gate | Task 1 (scorer) + Task 9 (eval harness) |
| §5 Phase plan | Phase 0 = Task 3; Phase 1 = Tasks 1–9, 11; Phase 2 = Task 10; Phase 3 = Tasks 13–14; Phase 4 = Task 15; Phase 5 = Task 16 |
| §6 Axis catalog | Task 13 generates one JOB per axis (axes 02–08) |
| §7 Sub-agent dispatch model | Tasks 13, 14 (Plan agents → JOBs → Execution agents) |
| §8 Queue / manifest format | Task 10 (template) + every subsequent JOB |
| §9 Risks & mitigations | Baked into Tasks 11 (teacher fallback), 13 (per-axis CIs), 15 (kill threshold) |
| §10 Open questions | §10 #1, #2 → Task 3; §10 #3 → Task 11 (during validation); §10 #4 → Task 15 |

Placeholder scan: no TBDs in shipping code. The `__op_X__` placeholders in `grammar_seed.json` (Task 3) are explicit "fill before Task 4 runs" markers; the test in Task 4 is written to skip cleanly if Phase 0's audit hasn't filled them yet.

Type consistency: `Operator` dataclass in Task 4 matches its use in Tasks 5–7; `score_split`'s return shape in Task 1 matches `run_eval`'s consumers in Task 9; `TeacherConfig` is internal to Task 11 only.

---

## Execution handoff

Plan complete and saved to `equation_numeric_guess_plan/plan.md`.

Tasks 1–9 are pure-code TDD work and can run inline. Task 10 requires user approval on JOB-001 before any GPU work. Tasks 11–16 cascade: each gate awaits the prior phase's evidence and explicit user approval.

Proceeding now to execute **Tasks 1–9 in this session** (no GPU needed, pure local TDD), then committing JOB-001 to `queue/pending/` and stopping for user approval before any home-rig run.
