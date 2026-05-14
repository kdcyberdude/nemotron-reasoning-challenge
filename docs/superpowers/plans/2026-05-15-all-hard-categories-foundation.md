# All-Hard-Categories Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the gate-quality foundation that every all-hard-categories axis experiment depends on — a multi-category Python verifier suite, a synth generator suite, a deterministic real-holdout splitter, a multi-backend eval harness, the 4B no-LoRA baseline measurement, and a TRL SFTTrainer wrapper plus STaR/RAFT rejection-sampling helpers, all gated by pytest.

**Architecture:** A `all_hard_categories_plan/ahc/` Python package, one focused module per concern. Verifiers and generators are siloed per category (`cipher`, `bit_manip`, `eq_numeric`, `cryptarithm` — the latter two cover both `_deduce` and `_guess` variants since the variants differ only in whether the query operator was seen in examples). The eval harness mirrors `nemotron_inference_home.py:172`'s `\boxed{}` extraction + numeric-tolerance-or-lowercase-string-match comparator. Wilson 95 % CI scoring is computed in pure Python (no scipy dep). The training wrapper takes one YAML config and produces an adapter directory; tests use a Mock model backend so no GPU is needed. A single GPU manifest `JOB-AHC-001` runs the 4B baseline.

**Tech Stack:** Python 3.11+, `uv` for dep management, `transformers` + `peft` (4B inference + LoRA), `trl>=0.12` (SFTTrainer), `vllm` (30B inference path; lazy-imported), `pandas` / `pyarrow` (parquet artifacts), `pytest` (tests), `tmux` for SSH sessions to the home rig at `192.168.1.65`.

**Reference spec:** [docs/superpowers/specs/2026-05-15-all-hard-categories-design.md](../specs/2026-05-15-all-hard-categories-design.md)

**Out of scope for this plan:** Group A-D axis experiments, combination phase, 30B cloud transfer. Those land in follow-up plans after this foundation merges.

---

## Task 1: `categories.py` — 6-hard-category enum + prompt heuristics

**Files:**
- Create: `all_hard_categories_plan/ahc/categories.py`
- Create: `all_hard_categories_plan/tests/test_categories.py`

Single source of truth for the 6-hard-category vocabulary. Provides a `Category` enum, a `classify_prompt(prompt: str) -> Category | None` function that uses the same heuristics found in `dataset/hard-categories-explained.md`, and a `reconcile()` helper that compares our heuristic against `dataset/train_categories.csv` for the 9501 labeled rows.

- [ ] **Step 1: Write the failing test**

Create `all_hard_categories_plan/tests/test_categories.py`:

```python
"""Tests for ahc.categories."""
from pathlib import Path

from all_hard_categories_plan.ahc import categories


def test_category_enum_has_six_hard():
    expected = {
        "cipher",
        "bit_manipulation",
        "equation_numeric_deduce",
        "equation_numeric_guess",
        "cryptarithm_deduce",
        "cryptarithm_guess",
    }
    assert {c.value for c in categories.Category} == expected


def test_classify_bit_manipulation_by_eight_bit_prompt():
    prompt = (
        "In Alice's Wonderland, a secret bit manipulation rule transforms "
        "8-bit binary numbers. The transformation involves operations like "
        "bit shifts, rotations, XOR, AND, OR, NOT, and possibly majority or "
        "choice functions.\n\n"
        "Here are some examples of input -> output:\n"
        "01010001 -> 11011101\n"
        "Now, determine the output for: 00110100"
    )
    assert categories.classify_prompt(prompt) == categories.Category.BIT_MANIPULATION


def test_classify_cipher_by_decrypt_keyword():
    prompt = (
        "In Alice's Wonderland, secret encryption rules are used on text. "
        "Here are some examples:\n"
        "ucoov pwgtfyoqg vorq yrjjoe -> queen discovers near valley\n"
        "Now, decrypt the following text: trb wzrswvog hffk"
    )
    assert categories.classify_prompt(prompt) == categories.Category.CIPHER


def test_classify_cryptarithm_deduce_uses_symbol_alphabet():
    prompt = (
        "In Alice's Wonderland, a secret set of transformation rules is applied "
        "to equations. Below are a few examples:\n"
        "`!*[{ = '\"[\n"
        "'*'> = ![@\n"
        "'-!` = \\\n"
        "`!*\\& = '@'{\n"
        "Now, determine the result for: [[-!'"
    )
    assert categories.classify_prompt(prompt) == categories.Category.CRYPTARITHM_DEDUCE


def test_classify_equation_numeric_deduce_uses_digit_alphabet():
    prompt = (
        "In Alice's Wonderland, a secret set of transformation rules is applied "
        "to equations. Below are a few examples:\n"
        "34/44 = 1\n"
        "41/32 = 9\n"
        "34|25 = 69\n"
        "87\\64 = 8853\n"
        "Now, determine the result for: 69/52"
    )
    assert categories.classify_prompt(prompt) == categories.Category.EQUATION_NUMERIC_DEDUCE


def test_classify_unknown_prompt_returns_none():
    assert categories.classify_prompt("hello, world!") is None


def test_reconcile_against_real_dataset_high_agreement():
    """Heuristic must agree with train_categories.csv on >= 99% of hard rows."""
    repo_root = Path(__file__).resolve().parents[2]
    cat_csv = repo_root / "dataset" / "train_categories.csv"
    train_csv = repo_root / "dataset" / "train.csv"
    if not cat_csv.exists() or not train_csv.exists():
        import pytest
        pytest.skip("dataset files not present")
    report = categories.reconcile(train_csv=train_csv, categories_csv=cat_csv)
    # Hard rows only: of the rows whose csv label is one of our six hard cats,
    # our classify_prompt must return the same value at least 99% of the time.
    assert report.hard_total > 0
    assert report.hard_agreement_rate >= 0.99, (
        f"hard agreement too low: {report.hard_agreement_rate:.3%} "
        f"({report.hard_agreed}/{report.hard_total})"
    )
```

- [ ] **Step 2: Run the test to verify it fails**

```bash
cd /Users/kd/Desktop/proj/kaggle/nemotron
uv run pytest all_hard_categories_plan/tests/test_categories.py -v
```

Expected: ImportError or AttributeError — module doesn't exist yet.

- [ ] **Step 3: Implement the module**

Create `all_hard_categories_plan/ahc/categories.py`:

```python
"""6-hard-category enum + prompt heuristics + reconciliation against train_categories.csv."""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path


class Category(str, Enum):
    CIPHER = "cipher"
    BIT_MANIPULATION = "bit_manipulation"
    EQUATION_NUMERIC_DEDUCE = "equation_numeric_deduce"
    EQUATION_NUMERIC_GUESS = "equation_numeric_guess"
    CRYPTARITHM_DEDUCE = "cryptarithm_deduce"
    CRYPTARITHM_GUESS = "cryptarithm_guess"


_BIT_LINE = re.compile(r"\b[01]{8}\s*->\s*[01]{8}\b")
_EIGHT_BIT_KEYWORD = re.compile(r"8-bit binary", re.IGNORECASE)
_CIPHER_KEYWORD = re.compile(r"\b(?:decrypt|encryption rules)\b", re.IGNORECASE)
_DIGIT_EQ = re.compile(r"\d{1,3}\s*[\/\\\|\?\@\!\#\$\%\^\&\*\(\)\[\]\{\}\<\>\+\-]\s*\d{1,3}\s*=\s*-?\d+")
_SYMBOL_EQ = re.compile(r"[`'\"!\@\#\$\%\^\&\*\(\)\[\]\{\}\<\>\/\\\?\|\;\:\.\+\-\_\=]{2,}\s*=\s*[`'\"!\@\#\$\%\^\&\*\(\)\[\]\{\}\<\>\/\\\?\|\;\:\.\+\-\_\=]+")


def _query_operator(prompt: str) -> str | None:
    """Extract the operator symbol from the final 'Now, determine...' query line."""
    m = re.search(r"determine the (?:result|output) for:\s*(\S.*?)(?:\n|$)", prompt)
    if not m:
        return None
    query = m.group(1).strip()
    # Strip leading operand
    op_chars = re.findall(r"[\/\\\|\?\@\!\#\$\%\^\&\*\(\)\[\]\{\}\<\>\+\-\_\=]+", query)
    return op_chars[0] if op_chars else None


def _example_operators(prompt: str) -> set[str]:
    """Set of operator symbols seen in the example lines (between intro and 'Now')."""
    intro_end = re.search(r"(?:examples?:|input -> output:)\s*\n", prompt)
    now = re.search(r"Now,\s+determine", prompt)
    if not intro_end or not now:
        return set()
    body = prompt[intro_end.end() : now.start()]
    ops: set[str] = set()
    for line in body.splitlines():
        # Strip operands, capture the connecting operator chunk
        m = re.match(r"\s*\S+?\s*([\/\\\|\?\@\!\#\$\%\^\&\*\(\)\[\]\{\}\<\>\+\-\_\=]+)\s*\S+\s*=", line)
        if m:
            ops.add(m.group(1))
    return ops


def classify_prompt(prompt: str) -> Category | None:
    """Heuristically classify a puzzle prompt into one of the 6 hard categories.

    Heuristics (in priority order):
      1. Contains '8-bit binary' OR has any 8-bit binary -> 8-bit binary line → BIT_MANIPULATION
      2. Contains 'decrypt' or 'encryption rules' → CIPHER
      3. Contains digit-only equation lines AND symbolic operators → EQUATION_NUMERIC_*
         GUESS variant if the query operator is not among example operators.
      4. Contains symbol-alphabet equations → CRYPTARITHM_*
         GUESS variant if the query operator is not among example operators.
      5. Otherwise → None
    """
    if _BIT_LINE.search(prompt) or _EIGHT_BIT_KEYWORD.search(prompt):
        return Category.BIT_MANIPULATION
    if _CIPHER_KEYWORD.search(prompt):
        return Category.CIPHER
    if _DIGIT_EQ.search(prompt):
        q_op = _query_operator(prompt)
        ex_ops = _example_operators(prompt)
        if q_op is not None and q_op not in ex_ops:
            return Category.EQUATION_NUMERIC_GUESS
        return Category.EQUATION_NUMERIC_DEDUCE
    if _SYMBOL_EQ.search(prompt):
        q_op = _query_operator(prompt)
        ex_ops = _example_operators(prompt)
        if q_op is not None and q_op not in ex_ops:
            return Category.CRYPTARITHM_GUESS
        return Category.CRYPTARITHM_DEDUCE
    return None


@dataclass(frozen=True)
class ReconcileReport:
    total: int
    hard_total: int
    hard_agreed: int
    disagreements: list[tuple[str, str, str]]  # (id, csv_label, our_label)

    @property
    def hard_agreement_rate(self) -> float:
        return self.hard_agreed / self.hard_total if self.hard_total else 0.0


def reconcile(train_csv: Path, categories_csv: Path) -> ReconcileReport:
    """Compare classify_prompt() against train_categories.csv on the labeled rows.

    Only counts rows whose CSV label is one of our 6 hard categories; ignores
    'gravity', 'numeral', 'unit_conversion' (we don't try to classify those here).
    """
    hard_set = {c.value for c in Category}
    cat_map: dict[str, str] = {}
    with open(categories_csv, newline="") as f:
        for row in csv.DictReader(f):
            cat_map[row["id"]] = row["category"]
    total = 0
    hard_total = 0
    hard_agreed = 0
    disagreements: list[tuple[str, str, str]] = []
    with open(train_csv, newline="") as f:
        for row in csv.DictReader(f):
            total += 1
            csv_cat = cat_map.get(row["id"])
            if csv_cat not in hard_set:
                continue
            hard_total += 1
            our = classify_prompt(row["prompt"])
            our_v = our.value if our else "none"
            if our_v == csv_cat:
                hard_agreed += 1
            else:
                disagreements.append((row["id"], csv_cat, our_v))
    return ReconcileReport(total=total, hard_total=hard_total, hard_agreed=hard_agreed, disagreements=disagreements)
```

- [ ] **Step 4: Run the tests to verify they pass**

```bash
cd /Users/kd/Desktop/proj/kaggle/nemotron
uv run pytest all_hard_categories_plan/tests/test_categories.py -v
```

Expected: 7 passed. The reconcile test may fail if the heuristic is too coarse — adjust the regexes (especially `_DIGIT_EQ` and `_SYMBOL_EQ`) until ≥ 99% hard agreement is reached. If the disagreement set is dominated by a single category, log it for follow-up.

- [ ] **Step 5: Commit**

```bash
cd /Users/kd/Desktop/proj/kaggle/nemotron
git add all_hard_categories_plan/ahc/categories.py all_hard_categories_plan/tests/test_categories.py
git commit -m "$(cat <<'EOF'
ahc: F1 categories enum + prompt heuristics + reconcile

Adds Category (6-value enum), classify_prompt() heuristic, and reconcile()
helper that cross-checks our heuristic against dataset/train_categories.csv.
Test gate: >= 99% hard-row agreement rate.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 2: `splits.py` — deterministic id-hash real-holdout splitter

**Files:**
- Create: `all_hard_categories_plan/ahc/splits.py`
- Create: `all_hard_categories_plan/tests/test_splits.py`

Split `dataset/train.csv` into per-category `train` / `holdout` parquets using a deterministic id-hash. Holdout size: target 200 rows per hard category, capped at 30 % of category size when smaller. Holdouts go to `data/splits/holdout_<category>.parquet`; train remainder goes to `data/splits/train_<category>.parquet`.

- [ ] **Step 1: Write the failing test**

Create `all_hard_categories_plan/tests/test_splits.py`:

```python
"""Tests for ahc.splits."""
import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from all_hard_categories_plan.ahc import splits
from all_hard_categories_plan.ahc.categories import Category


def _make_fake_csvs(tmp_path: Path) -> tuple[Path, Path]:
    """Generate 100 fake puzzles per hard category (600 rows total)."""
    train_rows = []
    cat_rows = []
    for cat in Category:
        for i in range(100):
            pid = hashlib.md5(f"{cat.value}-{i}".encode()).hexdigest()[:8]
            train_rows.append({"id": pid, "prompt": f"fake prompt for {cat.value} #{i}", "answer": str(i)})
            cat_rows.append({"id": pid, "category": cat.value, "status": "rule_found"})
    train_csv = tmp_path / "train.csv"
    cat_csv = tmp_path / "train_categories.csv"
    pd.DataFrame(train_rows).to_csv(train_csv, index=False)
    pd.DataFrame(cat_rows).to_csv(cat_csv, index=False)
    return train_csv, cat_csv


def test_split_is_deterministic(tmp_path):
    train_csv, cat_csv = _make_fake_csvs(tmp_path)
    out1 = tmp_path / "splits1"
    out2 = tmp_path / "splits2"
    splits.build_splits(train_csv=train_csv, categories_csv=cat_csv, out_dir=out1, holdout_target=20, seed=1234)
    splits.build_splits(train_csv=train_csv, categories_csv=cat_csv, out_dir=out2, holdout_target=20, seed=1234)
    for cat in Category:
        a = pd.read_parquet(out1 / f"holdout_{cat.value}.parquet")
        b = pd.read_parquet(out2 / f"holdout_{cat.value}.parquet")
        assert sorted(a["id"].tolist()) == sorted(b["id"].tolist()), f"{cat.value} not deterministic"


def test_holdout_size_is_capped(tmp_path):
    train_csv, cat_csv = _make_fake_csvs(tmp_path)
    out = tmp_path / "splits"
    splits.build_splits(train_csv=train_csv, categories_csv=cat_csv, out_dir=out, holdout_target=20, seed=1)
    for cat in Category:
        df = pd.read_parquet(out / f"holdout_{cat.value}.parquet")
        assert 18 <= len(df) <= 22, f"{cat.value} holdout size {len(df)} outside expected band"


def test_no_overlap_between_train_and_holdout(tmp_path):
    train_csv, cat_csv = _make_fake_csvs(tmp_path)
    out = tmp_path / "splits"
    splits.build_splits(train_csv=train_csv, categories_csv=cat_csv, out_dir=out, holdout_target=20, seed=42)
    for cat in Category:
        train_ids = set(pd.read_parquet(out / f"train_{cat.value}.parquet")["id"])
        holdout_ids = set(pd.read_parquet(out / f"holdout_{cat.value}.parquet")["id"])
        assert train_ids.isdisjoint(holdout_ids), f"{cat.value} has train/holdout overlap"
        assert len(train_ids) + len(holdout_ids) == 100, f"{cat.value} total != 100"


def test_manifest_written(tmp_path):
    train_csv, cat_csv = _make_fake_csvs(tmp_path)
    out = tmp_path / "splits"
    splits.build_splits(train_csv=train_csv, categories_csv=cat_csv, out_dir=out, holdout_target=15, seed=7)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["seed"] == 7
    assert manifest["holdout_target"] == 15
    assert all(c.value in manifest["per_category"] for c in Category)
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest all_hard_categories_plan/tests/test_splits.py -v
```

Expected: ImportError.

- [ ] **Step 3: Implement the module**

Create `all_hard_categories_plan/ahc/splits.py`:

```python
"""Deterministic id-hash real-holdout splitter.

Reads dataset/train.csv + dataset/train_categories.csv, splits each hard
category into a held-out parquet (target 200 rows; capped at 30% of the
category) and a train parquet (the remainder). Holdout selection is a
hash(seed, id) bucket — fully deterministic, reproducible across runs.
"""
from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .categories import Category


@dataclass(frozen=True)
class _Row:
    id: str
    prompt: str
    answer: str
    category: str


def _read_rows(train_csv: Path, categories_csv: Path) -> list[_Row]:
    cat_map: dict[str, str] = {}
    with open(categories_csv, newline="") as f:
        for row in csv.DictReader(f):
            cat_map[row["id"]] = row["category"]
    rows: list[_Row] = []
    with open(train_csv, newline="") as f:
        for row in csv.DictReader(f):
            cat = cat_map.get(row["id"])
            if cat is None:
                continue
            rows.append(_Row(id=row["id"], prompt=row["prompt"], answer=row["answer"], category=cat))
    return rows


def _hash_bucket(seed: int, pid: str, n_buckets: int = 1000) -> int:
    h = hashlib.md5(f"{seed}:{pid}".encode()).hexdigest()
    return int(h[:8], 16) % n_buckets


def build_splits(
    train_csv: Path,
    categories_csv: Path,
    out_dir: Path,
    holdout_target: int = 200,
    holdout_cap_frac: float = 0.30,
    seed: int = 20260515,
) -> dict:
    """Materialise per-category train/holdout parquets and a manifest.json.

    Returns the manifest dict (also written to disk).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = _read_rows(train_csv, categories_csv)
    hard_set = {c.value for c in Category}
    by_cat: dict[str, list[_Row]] = {c: [] for c in hard_set}
    for r in rows:
        if r.category in hard_set:
            by_cat[r.category].append(r)

    per_cat: dict[str, dict] = {}
    for cat in Category:
        cat_rows = by_cat[cat.value]
        n_total = len(cat_rows)
        if n_total == 0:
            per_cat[cat.value] = {"total": 0, "train": 0, "holdout": 0}
            continue
        target = min(holdout_target, int(n_total * holdout_cap_frac))
        # Sort rows by hash bucket (deterministic), take the lowest `target` for holdout.
        scored = sorted(cat_rows, key=lambda r: _hash_bucket(seed, r.id))
        holdout = scored[:target]
        train = scored[target:]
        train_df = pd.DataFrame(
            [{"id": r.id, "prompt": r.prompt, "answer": r.answer, "category": r.category} for r in train]
        )
        holdout_df = pd.DataFrame(
            [{"id": r.id, "prompt": r.prompt, "answer": r.answer, "category": r.category} for r in holdout]
        )
        train_df.to_parquet(out_dir / f"train_{cat.value}.parquet", index=False)
        holdout_df.to_parquet(out_dir / f"holdout_{cat.value}.parquet", index=False)
        per_cat[cat.value] = {"total": n_total, "train": len(train), "holdout": len(holdout)}

    manifest = {
        "seed": seed,
        "holdout_target": holdout_target,
        "holdout_cap_frac": holdout_cap_frac,
        "per_category": per_cat,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest all_hard_categories_plan/tests/test_splits.py -v
```

Expected: 4 passed.

- [ ] **Step 5: Materialise the real holdout split (idempotent, can re-run any time)**

```bash
uv run python -c "
from pathlib import Path
from all_hard_categories_plan.ahc.splits import build_splits
m = build_splits(
  train_csv=Path('dataset/train.csv'),
  categories_csv=Path('dataset/train_categories.csv'),
  out_dir=Path('all_hard_categories_plan/data/splits'),
  holdout_target=200,
  seed=20260515,
)
print(m)
"
```

Expected output: a dict with per-category counts. Verify each hard category has a non-zero `holdout` count and the `train + holdout == total`.

- [ ] **Step 6: Commit**

```bash
git add all_hard_categories_plan/ahc/splits.py all_hard_categories_plan/tests/test_splits.py all_hard_categories_plan/data/splits/
git commit -m "$(cat <<'EOF'
ahc: F2 deterministic id-hash splitter + materialised real holdouts

Splits dataset/train.csv into per-category train/holdout parquets via
md5(seed, id) bucketing. Holdout target 200, capped at 30% of category.
Materialises all_hard_categories_plan/data/splits/{train,holdout}_<cat>.parquet
plus a manifest.json. Deterministic and re-runnable.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 3: `verifiers/cipher.py` — substitution-cipher verifier

**Files:**
- Create: `all_hard_categories_plan/ahc/verifiers/cipher.py`
- Create: `all_hard_categories_plan/tests/test_verifier_cipher.py`

A cipher puzzle is a monoalphabetic substitution on letters (case-insensitive); spaces and punctuation pass through. The verifier infers the letter map from `(ciphertext, plaintext)` example pairs, then applies the map to the query ciphertext and compares to the candidate answer.

- [ ] **Step 1: Write the failing test**

Create `all_hard_categories_plan/tests/test_verifier_cipher.py`:

```python
"""Tests for ahc.verifiers.cipher."""
from all_hard_categories_plan.ahc.verifiers import cipher


def _build_pairs(plain: list[str], shift: int) -> list[tuple[str, str]]:
    """Caesar-shift each plaintext to build (cipher, plain) pairs."""
    def enc(s: str) -> str:
        out = []
        for ch in s:
            if ch.isalpha():
                base = ord("a") if ch.islower() else ord("A")
                out.append(chr((ord(ch) - base + shift) % 26 + base))
            else:
                out.append(ch)
        return "".join(out)
    return [(enc(p), p) for p in plain]


def test_verifier_accepts_correct_answer():
    pairs = _build_pairs(
        ["queen discovers near valley", "dragon dreams inside castle", "the golden dragon follows"],
        shift=3,
    )
    query_cipher = "fdw"  # caesar(3) of "cat"
    assert cipher.verify(examples=pairs, query=query_cipher, candidate="cat") is True


def test_verifier_rejects_wrong_answer():
    pairs = _build_pairs(["queen discovers"], shift=3)
    assert cipher.verify(examples=pairs, query="fdw", candidate="dog") is False


def test_verifier_returns_false_when_examples_inconsistent():
    pairs = [("aa", "bb"), ("aa", "cc")]
    assert cipher.verify(examples=pairs, query="aa", candidate="dd") is False


def test_verifier_handles_unmappable_query_char_gracefully():
    pairs = _build_pairs(["hello"], shift=5)
    assert cipher.verify(examples=pairs, query="zzz", candidate="anything") is False


def test_apply_map_returns_string():
    pairs = _build_pairs(["queen discovers near valley"], shift=3)
    out = cipher.apply_map(pairs, "fdw lpdjlqhv errn")
    assert out == "cat imagines book"
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest all_hard_categories_plan/tests/test_verifier_cipher.py -v
```

Expected: ImportError.

- [ ] **Step 3: Implement the cipher verifier**

Create `all_hard_categories_plan/ahc/verifiers/cipher.py`:

```python
"""Substitution-cipher verifier.

A puzzle is a list of (ciphertext, plaintext) example pairs sharing a single
letter mapping (case-insensitive; non-letters pass through). The verifier
infers the mapping from the examples, applies it to the query, compares to
the candidate answer (lowercase, whitespace-normalised).
"""
from __future__ import annotations


def _normalise(s: str) -> str:
    return " ".join(s.lower().strip().split())


def _infer_map(examples: list[tuple[str, str]]) -> dict[str, str] | None:
    """Build a lower-case cipher->plain dict; return None if examples are inconsistent."""
    mapping: dict[str, str] = {}
    for ct, pt in examples:
        ct_lo, pt_lo = ct.lower(), pt.lower()
        if len(ct_lo) != len(pt_lo):
            return None
        for c, p in zip(ct_lo, pt_lo):
            if c.isalpha():
                if c in mapping and mapping[c] != p:
                    return None
                mapping[c] = p
            else:
                # Non-letter: must map to itself
                if c != p:
                    return None
    return mapping


def apply_map(examples: list[tuple[str, str]], query: str) -> str | None:
    """Decrypt `query` using a mapping inferred from `examples`. Returns None if inconsistent."""
    mapping = _infer_map(examples)
    if mapping is None:
        return None
    out_chars: list[str] = []
    for ch in query.lower():
        if ch.isalpha():
            if ch not in mapping:
                return None  # unknown letter — cannot decrypt
            out_chars.append(mapping[ch])
        else:
            out_chars.append(ch)
    return "".join(out_chars)


def verify(examples: list[tuple[str, str]], query: str, candidate: str) -> bool:
    decoded = apply_map(examples, query)
    if decoded is None:
        return False
    return _normalise(decoded) == _normalise(candidate)
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest all_hard_categories_plan/tests/test_verifier_cipher.py -v
```

Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add all_hard_categories_plan/ahc/verifiers/cipher.py all_hard_categories_plan/tests/test_verifier_cipher.py
git commit -m "$(cat <<'EOF'
ahc: F3 cipher verifier — letter-map inference + apply

Substitution-cipher verifier infers letter mapping from example pairs,
decrypts query, compares to candidate (case-insensitive, whitespace-norm).
Returns False on inconsistency, unmappable query chars, or wrong answer.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 4: `verifiers/bit_manip.py` — 8-bit transform verifier

**Files:**
- Create: `all_hard_categories_plan/ahc/verifiers/bit_manip.py`
- Create: `all_hard_categories_plan/tests/test_verifier_bit_manip.py`

Bit-manipulation puzzles map 8-bit binary strings through a hidden combination of operators (rotate-left/right, shift-left/right, XOR-with-mask, NOT, AND-with-mask, OR-with-mask, byte-reverse). The verifier searches a small operator search space (≤ depth 3) for a program that maps every example correctly, then applies it to the query.

- [ ] **Step 1: Write the failing test**

Create `all_hard_categories_plan/tests/test_verifier_bit_manip.py`:

```python
"""Tests for ahc.verifiers.bit_manip."""
from all_hard_categories_plan.ahc.verifiers import bit_manip


def _bin8(n: int) -> str:
    return format(n & 0xFF, "08b")


def test_verifier_accepts_simple_xor_program():
    mask = 0xAA
    examples = [(_bin8(i), _bin8(i ^ mask)) for i in [0x01, 0x10, 0xFF, 0x55]]
    query = _bin8(0x42)
    expected = _bin8(0x42 ^ mask)
    assert bit_manip.verify(examples=examples, query=query, candidate=expected) is True


def test_verifier_rejects_wrong_candidate():
    mask = 0xAA
    examples = [(_bin8(i), _bin8(i ^ mask)) for i in [0x01, 0x10, 0xFF]]
    assert bit_manip.verify(examples=examples, query=_bin8(0x42), candidate=_bin8(0x99)) is False


def test_verifier_handles_not_program():
    examples = [(_bin8(i), _bin8(~i)) for i in [0x01, 0x55, 0xAA, 0xFF]]
    expected = _bin8(~0x42)
    assert bit_manip.verify(examples=examples, query=_bin8(0x42), candidate=expected) is True


def test_verifier_returns_false_when_no_program_fits():
    # Random pairs that no shallow program can fit
    examples = [
        (_bin8(0x01), _bin8(0xCC)),
        (_bin8(0x02), _bin8(0x33)),
        (_bin8(0xFF), _bin8(0x77)),
    ]
    assert bit_manip.verify(examples=examples, query=_bin8(0x00), candidate=_bin8(0x00)) is False


def test_apply_returns_none_when_no_program_fits():
    examples = [
        (_bin8(0x01), _bin8(0xCC)),
        (_bin8(0x02), _bin8(0x33)),
    ]
    assert bit_manip.apply(examples=examples, query=_bin8(0x00)) is None
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest all_hard_categories_plan/tests/test_verifier_bit_manip.py -v
```

Expected: ImportError.

- [ ] **Step 3: Implement the bit-manipulation verifier**

Create `all_hard_categories_plan/ahc/verifiers/bit_manip.py`:

```python
"""8-bit transform verifier.

Programs are short sequences of 8-bit operators applied left to right.
We brute-force search programs of length 1, 2, 3 that fit ALL example
pairs, then apply the first hit to the query.

Operator vocabulary (each is a function int->int constrained to 8 bits):
  - NOT (no params)
  - ROL k for k in 1..7
  - ROR k for k in 1..7
  - SHL k for k in 1..7 (logical, fills 0)
  - SHR k for k in 1..7 (logical, fills 0)
  - XOR mask for mask in {0x55, 0xAA, 0x0F, 0xF0, 0xFF}
  - REVBITS (mirror byte)

This is intentionally a small but expressive vocabulary; real puzzles may
require richer programs. F3 gate only requires the test cases pass.
"""
from __future__ import annotations

from itertools import product
from typing import Callable

Op = tuple[str, Callable[[int], int]]


def _ops() -> list[Op]:
    ops: list[Op] = []
    ops.append(("not", lambda x: (~x) & 0xFF))
    for k in range(1, 8):
        ops.append((f"rol{k}", lambda x, k=k: ((x << k) | (x >> (8 - k))) & 0xFF))
        ops.append((f"ror{k}", lambda x, k=k: ((x >> k) | (x << (8 - k))) & 0xFF))
        ops.append((f"shl{k}", lambda x, k=k: (x << k) & 0xFF))
        ops.append((f"shr{k}", lambda x, k=k: (x >> k) & 0xFF))
    for mask in (0x55, 0xAA, 0x0F, 0xF0, 0xFF):
        ops.append((f"xor{mask:02x}", lambda x, m=mask: x ^ m))

    def _revbits(x: int) -> int:
        return int(format(x, "08b")[::-1], 2)

    ops.append(("revbits", _revbits))
    return ops


_OPS = _ops()


def _apply_program(prog: tuple[Op, ...], x: int) -> int:
    for _, fn in prog:
        x = fn(x)
    return x & 0xFF


def _to_int(b: str) -> int:
    return int(b.strip(), 2)


def _to_bin8(x: int) -> str:
    return format(x & 0xFF, "08b")


def _search_program(examples: list[tuple[int, int]], max_depth: int = 3) -> tuple[Op, ...] | None:
    for depth in range(1, max_depth + 1):
        for combo in product(_OPS, repeat=depth):
            if all(_apply_program(combo, x) == y for x, y in examples):
                return combo
    return None


def apply(examples: list[tuple[str, str]], query: str) -> str | None:
    int_examples = [(_to_int(c), _to_int(p)) for c, p in examples]
    prog = _search_program(int_examples)
    if prog is None:
        return None
    return _to_bin8(_apply_program(prog, _to_int(query)))


def verify(examples: list[tuple[str, str]], query: str, candidate: str) -> bool:
    out = apply(examples, query)
    if out is None:
        return False
    return out == candidate.strip()
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest all_hard_categories_plan/tests/test_verifier_bit_manip.py -v
```

Expected: 5 passed (depth-3 search may take a few seconds; acceptable).

- [ ] **Step 5: Commit**

```bash
git add all_hard_categories_plan/ahc/verifiers/bit_manip.py all_hard_categories_plan/tests/test_verifier_bit_manip.py
git commit -m "$(cat <<'EOF'
ahc: F3 bit_manip verifier — depth<=3 program search

8-bit transform verifier brute-forces programs of length 1..3 from a small
operator vocabulary (NOT, ROL/ROR k, SHL/SHR k, XOR mask, REVBITS) until
one fits all example pairs, then applies to query. Coverage on real puzzles
is partial — known limit acknowledged in spec; expand vocabulary later if
verifier coverage on real holdout is too low.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 5: `verifiers/eq_numeric.py` — digit-equation rule verifier

**Files:**
- Create: `all_hard_categories_plan/ahc/verifiers/eq_numeric.py`
- Create: `all_hard_categories_plan/tests/test_verifier_eq_numeric.py`

Equation-numeric puzzles use one operator symbol per example; the operator's semantics may be unusual (concat, reverse-concat, digit-XOR, abs-diff, multiply-then-reverse, etc.). Per-symbol rule inference: for each operator symbol seen across examples, search a small rule vocabulary for one that fits all (lhs, rhs) pairs sharing that symbol. Apply the rule for the query's symbol. For `_guess` variants where the query symbol is unseen, default rule = abs-diff (the conventional fallback noted in `dataset/hard-categories-explained.md`).

- [ ] **Step 1: Write the failing test**

Create `all_hard_categories_plan/tests/test_verifier_eq_numeric.py`:

```python
"""Tests for ahc.verifiers.eq_numeric."""
from all_hard_categories_plan.ahc.verifiers import eq_numeric


def test_verifier_accepts_concat_op():
    # '|' rule = a concat b
    examples = [("12|34", "1234"), ("99|01", "9901")]
    assert eq_numeric.verify(examples=examples, query="56|78", candidate="5678") is True


def test_verifier_rejects_wrong_for_concat():
    examples = [("12|34", "1234"), ("99|01", "9901")]
    assert eq_numeric.verify(examples=examples, query="56|78", candidate="9999") is False


def test_verifier_handles_mixed_operators():
    # '|' = concat, '+' = a+b
    examples = [("12|34", "1234"), ("99|01", "9901"), ("10+20", "30"), ("5+5", "10")]
    assert eq_numeric.verify(examples=examples, query="3+4", candidate="7") is True


def test_verifier_guess_falls_back_to_absdiff():
    # Examples only define '+'; query uses unseen '?'
    examples = [("10+20", "30")]
    assert eq_numeric.verify(examples=examples, query="50?20", candidate="30") is True


def test_verifier_rejects_when_no_rule_fits():
    examples = [("12|34", "999"), ("13|45", "1"), ("19|02", "100")]  # no rule fits
    assert eq_numeric.verify(examples=examples, query="56|78", candidate="anything") is False
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest all_hard_categories_plan/tests/test_verifier_eq_numeric.py -v
```

Expected: ImportError.

- [ ] **Step 3: Implement the eq_numeric verifier**

Create `all_hard_categories_plan/ahc/verifiers/eq_numeric.py`:

```python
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


def _parse_line(line: str) -> tuple[int, str, int] | None:
    m = _LINE_RE.match(line)
    if not m:
        return None
    return int(m.group(1)), m.group(2), int(m.group(3))


def _fit_rule(pairs: list[tuple[int, int, int]]) -> str | None:
    for name, rule in _VOCAB.items():
        try:
            if all(rule(a, b) == r for a, b, r in pairs):
                return name
        except Exception:
            continue
    return None


def apply(examples: list[tuple[str, str]], query: str) -> str | None:
    # examples: list of (lhs_string e.g. "12|34", result_string e.g. "1234")
    grouped: dict[str, list[tuple[int, int, int]]] = {}
    for lhs, rhs in examples:
        try:
            result = int(rhs.strip())
        except ValueError:
            return None
        parsed = _parse_line(f"{lhs.strip()} {result}")
        if parsed is None:
            return None
        a, op, b = parsed
        grouped.setdefault(op, []).append((a, b, result))

    fitted: dict[str, str] = {}
    for op, pairs in grouped.items():
        rule_name = _fit_rule(pairs)
        if rule_name is None:
            return None
        fitted[op] = rule_name

    # Parse query
    qparsed = _parse_line(f"{query} 0") if "=" not in query else _parse_line(query.split("=")[0] + " 0")
    if qparsed is None:
        return None
    qa, qop, qb = qparsed
    rule_name = fitted.get(qop, _DEFAULT_GUESS_RULE)
    rule = _VOCAB[rule_name]
    try:
        return str(rule(qa, qb))
    except Exception:
        return None


def verify(examples: list[tuple[str, str]], query: str, candidate: str) -> bool:
    out = apply(examples, query)
    if out is None:
        return False
    return out.strip() == candidate.strip()
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest all_hard_categories_plan/tests/test_verifier_eq_numeric.py -v
```

Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add all_hard_categories_plan/ahc/verifiers/eq_numeric.py all_hard_categories_plan/tests/test_verifier_eq_numeric.py
git commit -m "$(cat <<'EOF'
ahc: F3 eq_numeric verifier — per-operator rule fit + abs-diff guess fallback

Groups examples by operator symbol, searches a 12-rule vocabulary for one
that fits each group, applies the query's operator's rule; falls back to
abs-diff when the query operator is unseen (guess variant). Vocabulary is
intentionally partial — real puzzles may need expansion.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 6: `verifiers/cryptarithm.py` — symbolic-equation rule verifier

**Files:**
- Create: `all_hard_categories_plan/ahc/verifiers/cryptarithm.py`
- Create: `all_hard_categories_plan/tests/test_verifier_cryptarithm.py`

Cryptarithm puzzles are eq_numeric-shaped but the alphabet is symbols rather than digits. Each puzzle has a hidden symbol↔digit bijection; example pairs constrain it. The verifier searches symbol-bijections that fit a single rule from the rule vocabulary across all examples; for the query's operator (seen or unseen), evaluates the rule on the bijection-decoded operands and re-encodes to symbols.

This is intentionally a baseline implementation; deeper coverage (mixed-operators-across-examples, the case `cryptarithm_plan/README.md` flags) can be added in a later iteration.

- [ ] **Step 1: Write the failing test**

Create `all_hard_categories_plan/tests/test_verifier_cryptarithm.py`:

```python
"""Tests for ahc.verifiers.cryptarithm."""
from all_hard_categories_plan.ahc.verifiers import cryptarithm


def test_verifier_accepts_simple_concat_with_bijection():
    # bijection: a=1 b=2 c=3 d=4 e=5 ; rule: concat_ab
    examples = [("ab|cd", "abcd"), ("ba|aa", "baaa")]
    assert cryptarithm.verify(examples=examples, query="ce|bb", candidate="cebb") is True


def test_verifier_rejects_wrong_candidate():
    examples = [("ab|cd", "abcd"), ("ba|aa", "baaa")]
    assert cryptarithm.verify(examples=examples, query="ce|bb", candidate="zzzz") is False


def test_verifier_handles_guess_with_default_rule():
    # Examples only have '|' = concat; query uses '?' (unseen) → default abs-diff via decoded ints
    examples = [("ab|cd", "abcd")]
    # In decoded ints: a=1, b=2, c=3, d=4 → ab=12, cd=34. Query ab?cd → abs(12-34)=22 → re-encode to bb
    assert cryptarithm.verify(examples=examples, query="ab?cd", candidate="bb") is True


def test_verifier_returns_false_when_no_bijection_fits():
    examples = [("ab|cd", "999")]  # impossible to fit
    assert cryptarithm.verify(examples=examples, query="ab|cd", candidate="anything") is False
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest all_hard_categories_plan/tests/test_verifier_cryptarithm.py -v
```

Expected: ImportError.

- [ ] **Step 3: Implement the cryptarithm verifier**

Create `all_hard_categories_plan/ahc/verifiers/cryptarithm.py`:

```python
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
    digits = list(range(10))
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
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest all_hard_categories_plan/tests/test_verifier_cryptarithm.py -v
```

Expected: 4 passed. The bijection search is `O(10!/(10-k)! * |rules|^|ops|)` — fine for k≤6 symbols and 1-2 operators (test cases). On real puzzles with 6-8 symbols + 2-3 operators, expect runs of ≤10s per puzzle; acceptable.

- [ ] **Step 5: Commit**

```bash
git add all_hard_categories_plan/ahc/verifiers/cryptarithm.py all_hard_categories_plan/tests/test_verifier_cryptarithm.py
git commit -m "$(cat <<'EOF'
ahc: F3 cryptarithm verifier — bijection x rule search

Symbol<->digit bijection search combined with eq_numeric rule fitting.
Defaults to abs-diff for unseen query operators (guess variant). Bounded
to <=10 distinct symbols and small rule vocabulary; partial coverage
on real puzzles noted in spec; expand later if needed.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 7: `generators/cipher.py` — synth cipher generator

**Files:**
- Create: `all_hard_categories_plan/ahc/generators/cipher.py`
- Create: `all_hard_categories_plan/tests/test_generator_cipher.py`

Generates synthetic cipher puzzles in the same prompt format as `train.csv`. Each puzzle: random alphabet permutation + a small word bank → 5 example sentences + 1 query sentence. Difficulty bin = `n_examples` (3..7) × `query_length` (4..12 words). Every generated row passes `verifiers.cipher.verify`.

- [ ] **Step 1: Write the failing test**

Create `all_hard_categories_plan/tests/test_generator_cipher.py`:

```python
"""Tests for ahc.generators.cipher."""
from all_hard_categories_plan.ahc.generators import cipher as cipher_gen
from all_hard_categories_plan.ahc.verifiers import cipher as cipher_vf


def test_generated_row_has_required_fields():
    row = cipher_gen.generate_one(seed=42, difficulty=2)
    for k in ("id", "prompt", "answer", "category", "examples", "query"):
        assert k in row, f"missing field {k}"
    assert row["category"] == "cipher"


def test_generated_row_passes_verifier():
    row = cipher_gen.generate_one(seed=42, difficulty=2)
    assert cipher_vf.verify(
        examples=row["examples"], query=row["query"], candidate=row["answer"]
    ) is True


def test_generator_is_deterministic():
    a = cipher_gen.generate_one(seed=99, difficulty=3)
    b = cipher_gen.generate_one(seed=99, difficulty=3)
    assert a == b


def test_generate_batch_produces_n_rows():
    rows = cipher_gen.generate_batch(n=10, seed=7, difficulty_bins=(1, 2, 3))
    assert len(rows) == 10
    assert all(cipher_vf.verify(r["examples"], r["query"], r["answer"]) for r in rows)
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest all_hard_categories_plan/tests/test_generator_cipher.py -v
```

Expected: ImportError.

- [ ] **Step 3: Implement the cipher generator**

Create `all_hard_categories_plan/ahc/generators/cipher.py`:

```python
"""Synthetic cipher puzzle generator.

Each puzzle: random monoalphabetic substitution applied to a small word bank.
Difficulty parameter scales (n_examples, query_length, vocab_size).
Output schema mirrors train.csv (id, prompt, answer) plus extra fields
(category, examples, query) for verifier round-tripping.
"""
from __future__ import annotations

import hashlib
import random
import string

WORD_BANK = [
    "queen", "discovers", "near", "valley", "dragon", "dreams", "inside", "castle",
    "student", "creates", "the", "magical", "door", "golden", "follows", "princess",
    "reads", "mysterious", "secret", "cat", "imagines", "book", "river", "sings",
    "alice", "wonders", "through", "garden", "rabbit", "vanishes", "into", "mirror",
    "knight", "guards", "ancient", "sword", "wizard", "studies", "old", "spell",
]


def _build_substitution(rng: random.Random) -> dict[str, str]:
    perm = list(string.ascii_lowercase)
    rng.shuffle(perm)
    return dict(zip(string.ascii_lowercase, perm))


def _encrypt(text: str, sub: dict[str, str]) -> str:
    out = []
    for ch in text.lower():
        if ch.isalpha():
            out.append(sub[ch])
        else:
            out.append(ch)
    return "".join(out)


def _difficulty_to_params(d: int) -> tuple[int, int, int]:
    """Return (n_examples, words_per_example, query_length)."""
    table = {
        1: (4, 3, 3),
        2: (5, 4, 4),
        3: (5, 5, 5),
        4: (6, 6, 5),
        5: (7, 7, 6),
    }
    return table.get(max(1, min(5, d)), (5, 4, 4))


def generate_one(seed: int, difficulty: int) -> dict:
    rng = random.Random(seed)
    sub = _build_substitution(rng)
    n_ex, w_per, q_len = _difficulty_to_params(difficulty)
    examples_pairs: list[tuple[str, str]] = []
    used_sents: set[str] = set()
    while len(examples_pairs) < n_ex:
        words = [rng.choice(WORD_BANK) for _ in range(w_per)]
        sent = " ".join(words)
        if sent in used_sents:
            continue
        used_sents.add(sent)
        examples_pairs.append((_encrypt(sent, sub), sent))
    query_words = [rng.choice(WORD_BANK) for _ in range(q_len)]
    query_plain = " ".join(query_words)
    query_cipher = _encrypt(query_plain, sub)
    body = "\n".join(f"{ct} -> {pt}" for ct, pt in examples_pairs)
    prompt = (
        "In Alice's Wonderland, secret encryption rules are used on text. "
        "Here are some examples:\n"
        f"{body}\n"
        f"Now, decrypt the following text: {query_cipher}"
    )
    pid = hashlib.md5(f"cipher:{seed}:{difficulty}".encode()).hexdigest()[:8]
    return {
        "id": pid,
        "category": "cipher",
        "prompt": prompt,
        "answer": query_plain,
        "examples": examples_pairs,
        "query": query_cipher,
    }


def generate_batch(n: int, seed: int, difficulty_bins: tuple[int, ...] = (1, 2, 3, 4, 5)) -> list[dict]:
    rng = random.Random(seed)
    rows: list[dict] = []
    for i in range(n):
        d = rng.choice(difficulty_bins)
        s = rng.randint(0, 2**31 - 1)
        rows.append(generate_one(seed=s, difficulty=d))
    return rows
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest all_hard_categories_plan/tests/test_generator_cipher.py -v
```

Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add all_hard_categories_plan/ahc/generators/cipher.py all_hard_categories_plan/tests/test_generator_cipher.py
git commit -m "$(cat <<'EOF'
ahc: F4 cipher generator — substitution + 5-bin difficulty

Synthetic cipher generator emits train.csv-format prompts with deterministic
seed -> substitution -> example sentences -> query. Every row round-trips
through verifiers.cipher.verify. 5 difficulty bins via (n_examples,
words_per_example, query_length).

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 8: `generators/bit_manip.py` — synth bit-manipulation generator

**Files:**
- Create: `all_hard_categories_plan/ahc/generators/bit_manip.py`
- Create: `all_hard_categories_plan/tests/test_generator_bit_manip.py`

Generates synthetic bit-manipulation puzzles. Each puzzle: random program (1..3 ops from `verifiers.bit_manip._OPS`) + 8 example bytes + 1 query byte. Every generated row passes `verifiers.bit_manip.verify`.

- [ ] **Step 1: Write the failing test**

Create `all_hard_categories_plan/tests/test_generator_bit_manip.py`:

```python
"""Tests for ahc.generators.bit_manip."""
from all_hard_categories_plan.ahc.generators import bit_manip as bm_gen
from all_hard_categories_plan.ahc.verifiers import bit_manip as bm_vf


def test_generated_row_has_required_fields():
    row = bm_gen.generate_one(seed=11, difficulty=2)
    for k in ("id", "prompt", "answer", "category", "examples", "query"):
        assert k in row
    assert row["category"] == "bit_manipulation"


def test_generated_row_passes_verifier():
    row = bm_gen.generate_one(seed=11, difficulty=2)
    assert bm_vf.verify(examples=row["examples"], query=row["query"], candidate=row["answer"]) is True


def test_generator_is_deterministic():
    a = bm_gen.generate_one(seed=33, difficulty=3)
    b = bm_gen.generate_one(seed=33, difficulty=3)
    assert a == b


def test_generate_batch():
    rows = bm_gen.generate_batch(n=8, seed=1, difficulty_bins=(1, 2))
    assert len(rows) == 8
    assert all(bm_vf.verify(r["examples"], r["query"], r["answer"]) for r in rows)
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest all_hard_categories_plan/tests/test_generator_bit_manip.py -v
```

Expected: ImportError.

- [ ] **Step 3: Implement the bit_manip generator**

Create `all_hard_categories_plan/ahc/generators/bit_manip.py`:

```python
"""Synthetic 8-bit transform puzzle generator.

Sample a program (1..3 ops drawn from verifiers.bit_manip._OPS), pick N example
bytes, apply the program to each, format as a bit_manipulation prompt.
Difficulty 1 = depth-1 program, 5 examples; difficulty 5 = depth-3, 8 examples.
"""
from __future__ import annotations

import hashlib
import random

from ..verifiers.bit_manip import _OPS, _apply_program, _to_bin8


def _difficulty_to_params(d: int) -> tuple[int, int]:
    """Return (program_depth, n_examples)."""
    table = {1: (1, 5), 2: (1, 6), 3: (2, 7), 4: (2, 8), 5: (3, 8)}
    return table.get(max(1, min(5, d)), (2, 7))


def generate_one(seed: int, difficulty: int) -> dict:
    rng = random.Random(seed)
    depth, n_ex = _difficulty_to_params(difficulty)
    prog = tuple(rng.choice(_OPS) for _ in range(depth))
    inputs: list[int] = []
    while len(inputs) < n_ex:
        x = rng.randint(0, 255)
        if x not in inputs:
            inputs.append(x)
    pairs = [(_to_bin8(x), _to_bin8(_apply_program(prog, x))) for x in inputs]
    while True:
        q = rng.randint(0, 255)
        if q not in inputs:
            break
    query_bin = _to_bin8(q)
    answer_bin = _to_bin8(_apply_program(prog, q))
    body = "\n".join(f"{a} -> {b}" for a, b in pairs)
    prompt = (
        "In Alice's Wonderland, a secret bit manipulation rule transforms 8-bit "
        "binary numbers. The transformation involves operations like bit shifts, "
        "rotations, XOR, AND, OR, NOT, and possibly majority or choice functions.\n\n"
        "Here are some examples of input -> output:\n"
        f"{body}\n"
        f"Now, determine the output for: {query_bin}"
    )
    pid = hashlib.md5(f"bit_manip:{seed}:{difficulty}".encode()).hexdigest()[:8]
    return {
        "id": pid,
        "category": "bit_manipulation",
        "prompt": prompt,
        "answer": answer_bin,
        "examples": pairs,
        "query": query_bin,
    }


def generate_batch(n: int, seed: int, difficulty_bins: tuple[int, ...] = (1, 2, 3, 4, 5)) -> list[dict]:
    rng = random.Random(seed)
    rows: list[dict] = []
    for _ in range(n):
        d = rng.choice(difficulty_bins)
        s = rng.randint(0, 2**31 - 1)
        rows.append(generate_one(seed=s, difficulty=d))
    return rows
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest all_hard_categories_plan/tests/test_generator_bit_manip.py -v
```

Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add all_hard_categories_plan/ahc/generators/bit_manip.py all_hard_categories_plan/tests/test_generator_bit_manip.py
git commit -m "$(cat <<'EOF'
ahc: F4 bit_manip generator — random program from verifier vocab

Samples a program (1..3 ops from verifiers.bit_manip._OPS), picks N example
bytes, applies program, emits train.csv-format prompt. Every row round-trips
through the verifier.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 9: `generators/eq_numeric.py` — synth digit-equation generator

**Files:**
- Create: `all_hard_categories_plan/ahc/generators/eq_numeric.py`
- Create: `all_hard_categories_plan/tests/test_generator_eq_numeric.py`

Generates synthetic digit-equation puzzles. Each puzzle: pick a rule per operator from the verifier rule vocabulary, pick operator symbols, sample example operands. For `_guess` variants, swap the query operator with one not seen in examples. Every generated row passes `verifiers.eq_numeric.verify`.

- [ ] **Step 1: Write the failing test**

Create `all_hard_categories_plan/tests/test_generator_eq_numeric.py`:

```python
"""Tests for ahc.generators.eq_numeric."""
from all_hard_categories_plan.ahc.generators import eq_numeric as gen
from all_hard_categories_plan.ahc.verifiers import eq_numeric as vf


def test_deduce_row_passes_verifier():
    row = gen.generate_one(seed=5, difficulty=2, variant="deduce")
    assert vf.verify(examples=row["examples"], query=row["query"], candidate=row["answer"]) is True
    assert row["category"] == "equation_numeric_deduce"


def test_guess_row_passes_verifier():
    row = gen.generate_one(seed=5, difficulty=2, variant="guess")
    assert vf.verify(examples=row["examples"], query=row["query"], candidate=row["answer"]) is True
    assert row["category"] == "equation_numeric_guess"


def test_generator_is_deterministic():
    a = gen.generate_one(seed=77, difficulty=3, variant="deduce")
    b = gen.generate_one(seed=77, difficulty=3, variant="deduce")
    assert a == b


def test_generate_batch_balanced():
    rows = gen.generate_batch(n=10, seed=1, variant="deduce", difficulty_bins=(1, 2, 3))
    assert len(rows) == 10
    assert all(vf.verify(r["examples"], r["query"], r["answer"]) for r in rows)
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest all_hard_categories_plan/tests/test_generator_eq_numeric.py -v
```

Expected: ImportError.

- [ ] **Step 3: Implement the eq_numeric generator**

Create `all_hard_categories_plan/ahc/generators/eq_numeric.py`:

```python
"""Synthetic digit-equation puzzle generator (deduce + guess variants)."""
from __future__ import annotations

import hashlib
import random

from ..verifiers.eq_numeric import _rule_vocabulary

_OP_POOL = list("|/\\?@!#$%^&*+-=")
_VOCAB = _rule_vocabulary()
_RULE_NAMES = list(_VOCAB.keys())


def _difficulty_to_params(d: int) -> tuple[int, int, int]:
    """Return (n_examples, n_distinct_ops, operand_max)."""
    table = {1: (3, 1, 9), 2: (4, 1, 99), 3: (4, 2, 99), 4: (5, 2, 999), 5: (6, 3, 999)}
    return table.get(max(1, min(5, d)), (4, 2, 99))


def generate_one(seed: int, difficulty: int, variant: str = "deduce") -> dict:
    assert variant in ("deduce", "guess")
    rng = random.Random(seed)
    n_ex, n_ops, op_max = _difficulty_to_params(difficulty)
    op_max = max(10, op_max)

    # Pick distinct operator symbols and assign each a rule
    ops = rng.sample(_OP_POOL, n_ops)
    op_rules = {op: rng.choice(_RULE_NAMES) for op in ops}
    examples: list[tuple[str, str]] = []
    for _ in range(n_ex):
        op = rng.choice(ops)
        rule = _VOCAB[op_rules[op]]
        # Try to find inputs whose result is sensible (not negative-only or absurd)
        for _attempt in range(20):
            a, b = rng.randint(1, op_max), rng.randint(1, op_max)
            try:
                r = rule(a, b)
                if r is None:
                    continue
                examples.append((f"{a}{op}{b}", str(r)))
                break
            except Exception:
                continue

    # Build query: deduce uses one of the seen operators; guess uses an unseen one
    if variant == "deduce":
        q_op = rng.choice(ops)
        q_rule = _VOCAB[op_rules[q_op]]
    else:
        unseen = [c for c in _OP_POOL if c not in ops]
        q_op = rng.choice(unseen)
        # In guess mode the verifier defaults to absdiff for unseen ops
        q_rule = _VOCAB["absdiff"]

    qa, qb = rng.randint(1, op_max), rng.randint(1, op_max)
    answer = str(q_rule(qa, qb))
    query_str = f"{qa}{q_op}{qb}"

    body = "\n".join(f"{lhs} = {rhs}" for lhs, rhs in examples)
    prompt = (
        "In Alice's Wonderland, a secret set of transformation rules is applied to "
        "equations. Below are a few examples:\n"
        f"{body}\n"
        f"Now, determine the result for: {query_str}"
    )
    cat = f"equation_numeric_{variant}"
    pid = hashlib.md5(f"{cat}:{seed}:{difficulty}".encode()).hexdigest()[:8]
    return {
        "id": pid,
        "category": cat,
        "prompt": prompt,
        "answer": answer,
        "examples": examples,
        "query": query_str,
    }


def generate_batch(n: int, seed: int, variant: str = "deduce", difficulty_bins: tuple[int, ...] = (1, 2, 3)) -> list[dict]:
    rng = random.Random(seed)
    rows: list[dict] = []
    for _ in range(n):
        d = rng.choice(difficulty_bins)
        s = rng.randint(0, 2**31 - 1)
        rows.append(generate_one(seed=s, difficulty=d, variant=variant))
    return rows
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest all_hard_categories_plan/tests/test_generator_eq_numeric.py -v
```

Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add all_hard_categories_plan/ahc/generators/eq_numeric.py all_hard_categories_plan/tests/test_generator_eq_numeric.py
git commit -m "$(cat <<'EOF'
ahc: F4 eq_numeric generator — deduce + guess variants

Per-operator rule sampling from verifier vocabulary; deduce uses seen ops in
the query, guess swaps to an unseen op (verifier falls back to absdiff).
Every row round-trips through the verifier.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 10: `generators/cryptarithm.py` — synth symbolic-equation generator

**Files:**
- Create: `all_hard_categories_plan/ahc/generators/cryptarithm.py`
- Create: `all_hard_categories_plan/tests/test_generator_cryptarithm.py`

Generates synthetic symbolic equations. Each puzzle: pick a symbol-bijection (k symbols → distinct digits 0..9), pick a rule per operator, sample example operand-symbol-strings, encode the result via the inverse bijection. Guess variant uses an unseen query operator. Every generated row passes `verifiers.cryptarithm.verify`.

- [ ] **Step 1: Write the failing test**

Create `all_hard_categories_plan/tests/test_generator_cryptarithm.py`:

```python
"""Tests for ahc.generators.cryptarithm."""
from all_hard_categories_plan.ahc.generators import cryptarithm as gen
from all_hard_categories_plan.ahc.verifiers import cryptarithm as vf


def test_deduce_row_passes_verifier():
    row = gen.generate_one(seed=11, difficulty=2, variant="deduce")
    assert vf.verify(examples=row["examples"], query=row["query"], candidate=row["answer"]) is True
    assert row["category"] == "cryptarithm_deduce"


def test_guess_row_passes_verifier():
    row = gen.generate_one(seed=11, difficulty=2, variant="guess")
    assert vf.verify(examples=row["examples"], query=row["query"], candidate=row["answer"]) is True
    assert row["category"] == "cryptarithm_guess"


def test_generator_is_deterministic():
    a = gen.generate_one(seed=44, difficulty=3, variant="deduce")
    b = gen.generate_one(seed=44, difficulty=3, variant="deduce")
    assert a == b
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest all_hard_categories_plan/tests/test_generator_cryptarithm.py -v
```

Expected: ImportError.

- [ ] **Step 3: Implement the cryptarithm generator**

Create `all_hard_categories_plan/ahc/generators/cryptarithm.py`:

```python
"""Synthetic symbolic-equation puzzle generator (deduce + guess variants).

Sample symbol<->digit bijection, rule per operator from the eq_numeric
vocabulary, example operand-strings; encode result via inverse bijection.
"""
from __future__ import annotations

import hashlib
import random

from ..verifiers.eq_numeric import _rule_vocabulary

_OP_POOL = list("|/\\?@!#$%^&*+-=")
_SYM_POOL = list("`'\"[]{}<>():.;~_")  # safe symbols, never collide with op pool
_VOCAB = _rule_vocabulary()
_RULE_NAMES = list(_VOCAB.keys())


def _difficulty_to_params(d: int) -> tuple[int, int, int, int]:
    """Return (n_examples, n_symbols, n_ops, max_digit_len)."""
    table = {
        1: (3, 4, 1, 2),
        2: (4, 5, 1, 2),
        3: (4, 6, 2, 3),
        4: (5, 7, 2, 3),
        5: (6, 8, 3, 3),
    }
    return table.get(max(1, min(5, d)), (4, 5, 1, 2))


def _encode(n: int, inv: dict[int, str]) -> str | None:
    try:
        return "".join(inv[int(d)] for d in str(abs(n)))
    except KeyError:
        return None


def generate_one(seed: int, difficulty: int, variant: str = "deduce") -> dict:
    assert variant in ("deduce", "guess")
    rng = random.Random(seed)
    n_ex, n_sym, n_ops, max_dl = _difficulty_to_params(difficulty)
    syms = rng.sample(_SYM_POOL, n_sym)
    digits = list(range(10))
    rng.shuffle(digits)
    digit_assign = digits[:n_sym]
    mapping = dict(zip(syms, digit_assign))
    inv = {v: k for k, v in mapping.items()}

    ops = rng.sample(_OP_POOL, n_ops)
    op_rules = {op: rng.choice(_RULE_NAMES) for op in ops}

    examples: list[tuple[str, str]] = []
    for _ in range(n_ex):
        op = rng.choice(ops)
        rule = _VOCAB[op_rules[op]]
        for _attempt in range(40):
            la = rng.randint(1, max_dl)
            lb = rng.randint(1, max_dl)
            a_sym = "".join(rng.choice(syms) for _ in range(la))
            b_sym = "".join(rng.choice(syms) for _ in range(lb))
            try:
                a = int("".join(str(mapping[c]) for c in a_sym))
                b = int("".join(str(mapping[c]) for c in b_sym))
                r = rule(a, b)
                r_sym = _encode(r, inv)
                if r_sym is None:
                    continue
                examples.append((f"{a_sym}{op}{b_sym}", r_sym))
                break
            except Exception:
                continue

    if variant == "deduce":
        q_op = rng.choice(ops)
        q_rule = _VOCAB[op_rules[q_op]]
    else:
        unseen = [c for c in _OP_POOL if c not in ops]
        q_op = rng.choice(unseen)
        q_rule = _VOCAB["absdiff"]

    for _attempt in range(40):
        la = rng.randint(1, max_dl)
        lb = rng.randint(1, max_dl)
        qa_sym = "".join(rng.choice(syms) for _ in range(la))
        qb_sym = "".join(rng.choice(syms) for _ in range(lb))
        try:
            qa = int("".join(str(mapping[c]) for c in qa_sym))
            qb = int("".join(str(mapping[c]) for c in qb_sym))
            qr = q_rule(qa, qb)
            qr_sym = _encode(qr, inv)
            if qr_sym is not None:
                break
        except Exception:
            continue
    else:
        raise RuntimeError("could not synthesise a query for this seed")

    query_str = f"{qa_sym}{q_op}{qb_sym}"
    body = "\n".join(f"{lhs} = {rhs}" for lhs, rhs in examples)
    prompt = (
        "In Alice's Wonderland, a secret set of transformation rules is applied to "
        "equations. Below are a few examples:\n"
        f"{body}\n"
        f"Now, determine the result for: {query_str}"
    )
    cat = f"cryptarithm_{variant}"
    pid = hashlib.md5(f"{cat}:{seed}:{difficulty}".encode()).hexdigest()[:8]
    return {
        "id": pid,
        "category": cat,
        "prompt": prompt,
        "answer": qr_sym,
        "examples": examples,
        "query": query_str,
    }


def generate_batch(n: int, seed: int, variant: str = "deduce", difficulty_bins: tuple[int, ...] = (1, 2, 3)) -> list[dict]:
    rng = random.Random(seed)
    rows: list[dict] = []
    for _ in range(n):
        d = rng.choice(difficulty_bins)
        s = rng.randint(0, 2**31 - 1)
        rows.append(generate_one(seed=s, difficulty=d, variant=variant))
    return rows
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest all_hard_categories_plan/tests/test_generator_cryptarithm.py -v
```

Expected: 3 passed. Bijection generation may occasionally fail for tight difficulty seeds → re-roll attempt loop catches this.

- [ ] **Step 5: Commit**

```bash
git add all_hard_categories_plan/ahc/generators/cryptarithm.py all_hard_categories_plan/tests/test_generator_cryptarithm.py
git commit -m "$(cat <<'EOF'
ahc: F4 cryptarithm generator — bijection + per-op rules + variants

Sample symbol<->digit bijection, pick rule per operator from eq_numeric
vocabulary, build example pairs and a query (deduce: seen op; guess: unseen
op + absdiff fallback). Every row round-trips through the verifier.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 11: `score.py` — `\boxed{}` extractor + Wilson 95% CI scorer

**Files:**
- Create: `all_hard_categories_plan/ahc/score.py`
- Create: `all_hard_categories_plan/tests/test_score.py`

Mirrors the matcher in `nemotron_inference_home.py:172`: extract the inner string of the last `\boxed{...}` in the model output (greedy match), then compare against gold using:
1. If both parse as numbers (allowing trailing `/`, leading zeros, etc.): numeric equality with tolerance 1e-6.
2. Otherwise: case-insensitive whitespace-normalised string equality.

Wilson 95% CI is implemented manually (no scipy dep).

- [ ] **Step 1: Write the failing test**

Create `all_hard_categories_plan/tests/test_score.py`:

```python
"""Tests for ahc.score."""
import math

from all_hard_categories_plan.ahc import score


def test_extract_boxed_simple():
    assert score.extract_boxed("Therefore the answer is \\boxed{42}.") == "42"


def test_extract_boxed_returns_last_when_multiple():
    text = "First guess: \\boxed{1}. Final answer: \\boxed{99}."
    assert score.extract_boxed(text) == "99"


def test_extract_boxed_handles_nested_braces():
    text = "Final: \\boxed{f(x) = {a, b}}"
    assert score.extract_boxed(text) == "f(x) = {a, b}"


def test_extract_boxed_returns_none_when_missing():
    assert score.extract_boxed("no answer here") is None


def test_compare_numeric_equal_with_tolerance():
    assert score.compare("42", "42.0000001") is True


def test_compare_numeric_not_equal():
    assert score.compare("42", "43") is False


def test_compare_string_case_insensitive_whitespace_norm():
    assert score.compare("Hello World", "  hello   world  ") is True


def test_compare_mixed_string_numeric_falls_back_to_string():
    assert score.compare("17/", "17/") is True
    assert score.compare("17/", "17") is False


def test_wilson_ci_known_values():
    # 50/100 → ~ (0.402, 0.597) at 95% (Wilson)
    lo, hi = score.wilson_ci(50, 100, z=1.96)
    assert math.isclose(lo, 0.4038, abs_tol=0.005)
    assert math.isclose(hi, 0.5962, abs_tol=0.005)


def test_wilson_ci_zero_success():
    lo, hi = score.wilson_ci(0, 50, z=1.96)
    assert lo == 0.0
    assert 0.0 < hi < 0.10


def test_score_split_returns_per_category_breakdown():
    rows = [
        {"id": "a", "category": "cipher", "answer": "cat", "model_output": "X \\boxed{cat}"},
        {"id": "b", "category": "cipher", "answer": "dog", "model_output": "X \\boxed{cat}"},
        {"id": "c", "category": "bit_manipulation", "answer": "00001111", "model_output": "X \\boxed{00001111}"},
    ]
    result = score.score_split(rows)
    assert result["overall"]["correct"] == 2
    assert result["overall"]["total"] == 3
    assert result["by_category"]["cipher"]["correct"] == 1
    assert result["by_category"]["bit_manipulation"]["correct"] == 1
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest all_hard_categories_plan/tests/test_score.py -v
```

Expected: ImportError.

- [ ] **Step 3: Implement the score module**

Create `all_hard_categories_plan/ahc/score.py`:

```python
"""\\boxed{} extractor + numeric-or-string comparator + Wilson 95% CI scorer.

Mirrors nemotron_inference_home.py:172 matcher logic. No scipy dep.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Iterable


def extract_boxed(text: str) -> str | None:
    """Return the contents of the LAST \\boxed{...} in `text`, brace-balanced.

    Returns None if no \\boxed{ found.
    """
    needle = r"\boxed{"
    idx = text.rfind(needle)
    if idx < 0:
        return None
    start = idx + len(needle)
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i]
        i += 1
    return None


def _try_float(s: str) -> float | None:
    try:
        return float(s.strip())
    except (ValueError, TypeError):
        return None


def _normalise_string(s: str) -> str:
    return " ".join(s.lower().strip().split())


def compare(candidate: str, gold: str, tol: float = 1e-6) -> bool:
    """Numeric equality with tolerance if BOTH parse as floats; else string equality (lowercased, whitespace-normalised)."""
    if candidate is None or gold is None:
        return False
    cf, gf = _try_float(candidate), _try_float(gold)
    if cf is not None and gf is not None:
        return math.isclose(cf, gf, abs_tol=tol, rel_tol=tol)
    return _normalise_string(candidate) == _normalise_string(gold)


def wilson_ci(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score 95% confidence interval (z=1.96 by default).

    Edge cases: total=0 → (0, 0); successes=0 → lower bound is exactly 0.
    """
    if total == 0:
        return 0.0, 0.0
    p = successes / total
    z2 = z * z
    denom = 1 + z2 / total
    centre = (p + z2 / (2 * total)) / denom
    margin = (z * math.sqrt(p * (1 - p) / total + z2 / (4 * total * total))) / denom
    lo = max(0.0, centre - margin)
    hi = min(1.0, centre + margin)
    if successes == 0:
        lo = 0.0
    if successes == total:
        hi = 1.0
    return lo, hi


def score_split(rows: Iterable[dict]) -> dict:
    """Score a list of rows with fields {id, category, answer, model_output}.

    Returns {overall: {correct, total, accuracy, wilson_lo, wilson_hi},
             by_category: {<cat>: {...}}}
    """
    by_cat_correct: dict[str, int] = defaultdict(int)
    by_cat_total: dict[str, int] = defaultdict(int)
    overall_correct = 0
    overall_total = 0
    for row in rows:
        cat = row["category"]
        gold = row["answer"]
        candidate = extract_boxed(row.get("model_output", "") or "")
        ok = candidate is not None and compare(candidate, gold)
        by_cat_total[cat] += 1
        overall_total += 1
        if ok:
            by_cat_correct[cat] += 1
            overall_correct += 1
    o_lo, o_hi = wilson_ci(overall_correct, overall_total)
    return {
        "overall": {
            "correct": overall_correct,
            "total": overall_total,
            "accuracy": overall_correct / overall_total if overall_total else 0.0,
            "wilson_lo": o_lo,
            "wilson_hi": o_hi,
        },
        "by_category": {
            cat: {
                "correct": by_cat_correct[cat],
                "total": by_cat_total[cat],
                "accuracy": by_cat_correct[cat] / by_cat_total[cat] if by_cat_total[cat] else 0.0,
                "wilson_lo": wilson_ci(by_cat_correct[cat], by_cat_total[cat])[0],
                "wilson_hi": wilson_ci(by_cat_correct[cat], by_cat_total[cat])[1],
            }
            for cat in by_cat_total
        },
    }
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest all_hard_categories_plan/tests/test_score.py -v
```

Expected: 11 passed.

- [ ] **Step 5: Commit**

```bash
git add all_hard_categories_plan/ahc/score.py all_hard_categories_plan/tests/test_score.py
git commit -m "$(cat <<'EOF'
ahc: F5 score.py — \\boxed{} extractor + Wilson CI + per-category scorer

Greedy last-boxed extraction with brace balancing; numeric-tolerance OR
lowercase-whitespace-normalised string comparison; Wilson 95% CI in pure
Python; per-category + overall breakdown.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 12: `eval.py` — multi-category eval harness with HF / vLLM / Mock backends

**Files:**
- Create: `all_hard_categories_plan/ahc/eval.py`
- Create: `all_hard_categories_plan/tests/test_eval.py`

Loads a parquet split, runs prompts through a configurable backend, scores via `score.score_split`, writes `eval.json`. Backends:
- `MockBackend` — deterministic dict lookup for tests
- `HFBackend` — `transformers` + optional `peft` adapter; lazy-imported
- `VLLMBackend` — `vllm` + optional adapter; lazy-imported

- [ ] **Step 1: Write the failing test**

Create `all_hard_categories_plan/tests/test_eval.py`:

```python
"""Tests for ahc.eval (Mock backend only; HF/vLLM are GPU/integration-tested)."""
import json
from pathlib import Path

import pandas as pd

from all_hard_categories_plan.ahc.eval import MockBackend, run_eval


def _make_split(tmp_path: Path) -> Path:
    df = pd.DataFrame([
        {"id": "1", "prompt": "P1", "answer": "cat", "category": "cipher"},
        {"id": "2", "prompt": "P2", "answer": "dog", "category": "cipher"},
        {"id": "3", "prompt": "P3", "answer": "00001111", "category": "bit_manipulation"},
    ])
    p = tmp_path / "split.parquet"
    df.to_parquet(p, index=False)
    return p


def test_run_eval_with_mock_backend(tmp_path):
    split = _make_split(tmp_path)
    out = tmp_path / "eval.json"
    backend = MockBackend(completions={
        "P1": "Final answer: \\boxed{cat}",
        "P2": "Final answer: \\boxed{cat}",
        "P3": "Final: \\boxed{00001111}",
    })
    run_eval(split=split, backend=backend, output=out, exp_id="test_exp")
    result = json.loads(out.read_text())
    assert result["exp_id"] == "test_exp"
    assert result["overall"]["correct"] == 2
    assert result["overall"]["total"] == 3
    assert result["by_category"]["cipher"]["correct"] == 1
    assert result["by_category"]["bit_manipulation"]["correct"] == 1


def test_run_eval_writes_per_row_predictions(tmp_path):
    split = _make_split(tmp_path)
    out = tmp_path / "eval.json"
    backend = MockBackend(completions={"P1": "\\boxed{cat}", "P2": "\\boxed{cat}", "P3": "\\boxed{00001111}"})
    run_eval(split=split, backend=backend, output=out, exp_id="t", store_per_row=True)
    result = json.loads(out.read_text())
    assert "rows" in result
    assert len(result["rows"]) == 3
    assert all("model_output" in r and "extracted" in r and "correct" in r for r in result["rows"])
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest all_hard_categories_plan/tests/test_eval.py -v
```

Expected: ImportError.

- [ ] **Step 3: Implement the eval module**

Create `all_hard_categories_plan/ahc/eval.py`:

```python
"""Multi-category eval harness. HF + vLLM + Mock backends. Writes eval.json."""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import pandas as pd

from .score import compare, extract_boxed, score_split


class Backend(Protocol):
    name: str

    def generate(self, prompts: list[str], max_tokens: int, temperature: float) -> list[str]:
        ...


@dataclass
class MockBackend:
    """Dict lookup for tests. completions: prompt -> completion text."""
    completions: dict[str, str]
    name: str = "mock"

    def generate(self, prompts: list[str], max_tokens: int = 7680, temperature: float = 0.0) -> list[str]:
        return [self.completions.get(p, "") for p in prompts]


def _load_split(split: Path) -> pd.DataFrame:
    if split.suffix == ".parquet":
        return pd.read_parquet(split)
    if split.suffix == ".csv":
        return pd.read_csv(split)
    raise ValueError(f"unsupported split format: {split.suffix}")


def run_eval(
    split: Path,
    backend: Backend,
    output: Path,
    exp_id: str,
    max_tokens: int = 7680,
    temperature: float = 0.0,
    store_per_row: bool = False,
) -> dict:
    df = _load_split(split)
    prompts = df["prompt"].tolist()
    started = time.time()
    completions = backend.generate(prompts, max_tokens=max_tokens, temperature=temperature)
    wall = time.time() - started

    rows: list[dict] = []
    for i, row in df.iterrows():
        completion = completions[i] if i < len(completions) else ""
        extracted = extract_boxed(completion)
        ok = extracted is not None and compare(extracted, row["answer"])
        rows.append({
            "id": row["id"],
            "category": row["category"],
            "answer": row["answer"],
            "model_output": completion,
            "extracted": extracted,
            "correct": ok,
        })

    summary = score_split(rows)
    summary["exp_id"] = exp_id
    summary["backend"] = backend.name
    summary["wall_seconds"] = wall
    summary["split"] = str(split)
    if store_per_row:
        summary["rows"] = rows

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2))
    return summary


# --- Lazy backends (HF + vLLM) ---


def make_hf_backend(model: str, adapter: str | None = None, device_map: str = "auto") -> Backend:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch

    tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    mdl = AutoModelForCausalLM.from_pretrained(
        model, torch_dtype=torch.bfloat16, device_map=device_map, trust_remote_code=True
    )
    if adapter:
        from peft import PeftModel

        mdl = PeftModel.from_pretrained(mdl, adapter)
    mdl.eval()

    @dataclass
    class HFBackend:
        name: str = f"hf:{model}" + (f"+{adapter}" if adapter else "")

        def generate(self, prompts: list[str], max_tokens: int = 7680, temperature: float = 0.0) -> list[str]:
            outputs = []
            for p in prompts:
                msgs = [{"role": "user", "content": p}]
                text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
                text = text + "Therefore, the final answer is \\boxed{"
                inputs = tok(text, return_tensors="pt").to(mdl.device)
                with torch.no_grad():
                    out = mdl.generate(
                        **inputs, max_new_tokens=max_tokens, do_sample=False, temperature=temperature or 1.0,
                        pad_token_id=tok.eos_token_id,
                    )
                gen = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
                outputs.append("\\boxed{" + gen)
            return outputs

    return HFBackend()


def make_vllm_backend(model: str, adapter: str | None = None, gpu_memory_utilization: float = 0.9) -> Backend:
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    llm = LLM(
        model=model, trust_remote_code=True, gpu_memory_utilization=gpu_memory_utilization,
        enable_lora=bool(adapter), max_lora_rank=32 if adapter else None,
    )
    lora_req = LoRARequest("ahc_adapter", 1, adapter) if adapter else None

    @dataclass
    class VLLMBackend:
        name: str = f"vllm:{model}" + (f"+{adapter}" if adapter else "")

        def generate(self, prompts: list[str], max_tokens: int = 7680, temperature: float = 0.0) -> list[str]:
            sp = SamplingParams(temperature=temperature, max_tokens=max_tokens, top_p=1.0)
            tok = llm.get_tokenizer()
            full_prompts = []
            for p in prompts:
                msgs = [{"role": "user", "content": p}]
                text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
                full_prompts.append(text + "Therefore, the final answer is \\boxed{")
            outs = llm.generate(full_prompts, sp, lora_request=lora_req)
            return ["\\boxed{" + o.outputs[0].text for o in outs]

    return VLLMBackend()


# --- CLI ---


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--exp-id", type=str, required=True)
    ap.add_argument("--backend", choices=["hf", "vllm", "mock"], required=True)
    ap.add_argument("--model", type=str, default="nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16")
    ap.add_argument("--adapter", type=str, default=None)
    ap.add_argument("--max-tokens", type=int, default=7680)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--store-per-row", action="store_true")
    args = ap.parse_args()

    if args.backend == "mock":
        raise SystemExit("Mock backend is for tests only; use hf or vllm from CLI.")
    backend = make_hf_backend(args.model, args.adapter) if args.backend == "hf" else make_vllm_backend(args.model, args.adapter)
    run_eval(
        split=args.split, backend=backend, output=args.output, exp_id=args.exp_id,
        max_tokens=args.max_tokens, temperature=args.temperature, store_per_row=args.store_per_row,
    )


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest all_hard_categories_plan/tests/test_eval.py -v
```

Expected: 2 passed.

- [ ] **Step 5: Commit**

```bash
git add all_hard_categories_plan/ahc/eval.py all_hard_categories_plan/tests/test_eval.py
git commit -m "$(cat <<'EOF'
ahc: F5 eval harness — Mock + HF + vLLM backends, writes eval.json

Multi-category evaluator: loads split parquet, runs prompts through chosen
backend (Mock for tests, HF/vLLM for GPU runs), scores via score_split,
writes per-category + overall accuracy + Wilson CI to eval.json. CLI entry
point under __main__.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 13: F6 — write the JOB-AHC-001 baseline manifest (queued, awaits user approval)

**Files:**
- Create: `all_hard_categories_plan/queue/pending/JOB-AHC-001.md`

This is the only foundation GPU job. It runs the 4B no-LoRA inference on the 6 real holdouts plus a small synth holdout, populating `runs/baseline_4b/eval.json`. Every subsequent axis is compared against this number.

- [ ] **Step 1: Generate the baseline synth holdout (CPU only)**

```bash
cd /Users/kd/Desktop/proj/kaggle/nemotron
mkdir -p all_hard_categories_plan/data/synth
uv run python -c "
import json
from pathlib import Path
import pandas as pd
from all_hard_categories_plan.ahc.generators import cipher, bit_manip, eq_numeric, cryptarithm
rows = []
rows += cipher.generate_batch(n=50, seed=20260516)
rows += bit_manip.generate_batch(n=50, seed=20260516)
rows += eq_numeric.generate_batch(n=50, seed=20260516, variant='deduce')
rows += eq_numeric.generate_batch(n=50, seed=20260516, variant='guess')
rows += cryptarithm.generate_batch(n=50, seed=20260516, variant='deduce')
rows += cryptarithm.generate_batch(n=50, seed=20260516, variant='guess')
df = pd.DataFrame([{'id': r['id'], 'prompt': r['prompt'], 'answer': r['answer'], 'category': r['category']} for r in rows])
df.to_parquet('all_hard_categories_plan/data/synth/baseline_holdout.parquet', index=False)
print('synth baseline holdout:', len(df), 'rows', df['category'].value_counts().to_dict())
"
```

Expected: 300-row parquet at `all_hard_categories_plan/data/synth/baseline_holdout.parquet`, evenly distributed across the 6 categories.

- [ ] **Step 2: Stitch the 6 per-category real holdouts into one combined parquet**

```bash
cd /Users/kd/Desktop/proj/kaggle/nemotron
uv run python -c "
import pandas as pd
from pathlib import Path
from all_hard_categories_plan.ahc.categories import Category
parts = [pd.read_parquet(f'all_hard_categories_plan/data/splits/holdout_{c.value}.parquet') for c in Category]
df = pd.concat(parts, ignore_index=True)
df.to_parquet('all_hard_categories_plan/data/splits/holdout_all.parquet', index=False)
print('combined real holdout:', len(df), 'rows', df['category'].value_counts().to_dict())
"
```

- [ ] **Step 3: Write the queue manifest**

Create `all_hard_categories_plan/queue/pending/JOB-AHC-001.md`:

```markdown
---
id: JOB-AHC-001
axis: F6_baseline
variant: 4b_no_lora_real_plus_synth
hypothesis: "Establishes the 4B no-LoRA baseline on the combined real holdout (one row per hard category, ~200/category, 1200 total) AND a 300-row synth holdout (50/category). Every Group A-D axis is compared against these two numbers."
model: nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
gpus: "5090:0 (preferred — 32 GB headroom for vLLM); fallback 4090:5 if 5090s busy"
estimated_wall: "~3h (1500 prompts × ~7s greedy decode w/ chat template at vLLM throughput)"
training_command: |
  # No training — inference only.
eval_command: |
  CUDA_VISIBLE_DEVICES=0 uv run python -m all_hard_categories_plan.ahc.eval \
    --split all_hard_categories_plan/data/splits/holdout_all.parquet \
    --backend vllm \
    --model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 \
    --output all_hard_categories_plan/runs/baseline_4b/eval_real.json \
    --exp-id baseline_4b_real \
    --store-per-row
followup_eval_command: |
  CUDA_VISIBLE_DEVICES=0 uv run python -m all_hard_categories_plan.ahc.eval \
    --split all_hard_categories_plan/data/synth/baseline_holdout.parquet \
    --backend vllm \
    --model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 \
    --output all_hard_categories_plan/runs/baseline_4b/eval_synth.json \
    --exp-id baseline_4b_synth \
    --store-per-row
success_criterion: |
  Two JSONs written; both report per-category accuracy + Wilson CI; the
  six per-category accuracies on real become the AHC anchors. No specific
  threshold — this is measurement.
rollback: |
  rm -rf all_hard_categories_plan/runs/baseline_4b/
---

# Notes

- Pure measurement: no LoRA, no training.
- vLLM is the production engine — same engine Kaggle uses, so the numbers we measure here are directly comparable to leaderboard expectations.
- `enable_thinking=True` on the chat template per the cipher_plan/JOB-001 precedent — Kaggle does this, so any "model emitted a long ramble" is expected, not a bug.
- Two result files: real (ground-truth from train.csv slice) and synth (from our generators). Comparing real-vs-synth baseline gap tells us how much the synth distribution drifts from real before any training.
- Per-row outputs are stored (`--store-per-row`) so axis runs can compare not only accuracies but also which specific rows the baseline gets right vs wrong (qualitative inspection).

# Risks / failure modes

- vLLM Nemotron-H load failure: existing `nemotron_inference_home.py` loads it cleanly with `trust_remote_code=True`; the eval module passes that.
- `enable_thinking=True` outputs are very long; total wall could exceed estimate. If it does, file a follow-up to lower max_tokens or disable thinking; do not block on this run.
- Greedy at temp=0 may show small non-determinism due to vLLM kernels. If observed, document but do not block.

# Result (filled when moved to done/)

- accuracy_real_per_category: TBD
- wilson_lower_real: TBD
- accuracy_synth_per_category: TBD
- per_category_synth_real_gap: TBD
- artifact: all_hard_categories_plan/runs/baseline_4b/
```

- [ ] **Step 4: Update README status table to reflect F6 queued**

In `all_hard_categories_plan/README.md`, find the row `| F6 — 4B baseline (no-LoRA) on 6 holdouts | ⏸ awaits JOB-AHC-001 approval |` and leave as-is (already correct).

- [ ] **Step 5: Commit**

```bash
git add all_hard_categories_plan/queue/pending/JOB-AHC-001.md all_hard_categories_plan/data/synth/ all_hard_categories_plan/data/splits/holdout_all.parquet
git commit -m "$(cat <<'EOF'
ahc: F6 queue JOB-AHC-001 — 4B no-LoRA baseline manifest

Materialises the 300-row synth baseline holdout (50/category) and the 1200-row
combined real holdout (one row per hard category aggregated). Queues
JOB-AHC-001 awaiting approval; runs vLLM 4B no-LoRA inference twice (real
+ synth), writes per-row outputs, becomes the AHC accuracy anchor for every
subsequent axis.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

- [ ] **Step 6: Surface the manifest to the user (chat output, not a code step)**

After committing, send this in chat verbatim:

> JOB-AHC-001 (F6 — 4B no-LoRA baseline) is queued at `all_hard_categories_plan/queue/pending/JOB-AHC-001.md`. Reply `approve JOB-AHC-001` to launch on the home rig, or `reject JOB-AHC-001: <reason>` to revise.

---

## Task 14: `train_sft.py` — TRL SFTTrainer wrapper, single YAML drives one run

**Files:**
- Create: `all_hard_categories_plan/ahc/train_sft.py`
- Create: `all_hard_categories_plan/tests/test_train_sft.py`

A thin wrapper around TRL's `SFTTrainer`. Reads one YAML config (model name, LoRA settings, data parquet, hyperparams, output dir), produces an adapter directory + `train.log`. Test uses a Mock-backed flow that exercises the config-loading + dataset-formatting paths without invoking any GPU code.

- [ ] **Step 1: Write the failing test**

Create `all_hard_categories_plan/tests/test_train_sft.py`:

```python
"""Tests for ahc.train_sft.

Tests cover the no-GPU surface: config parsing, dataset formatting, output
directory creation. Actual training is exercised separately by axis jobs.
"""
import json
from pathlib import Path

import pandas as pd
import pytest

from all_hard_categories_plan.ahc import train_sft


def _make_train_data(tmp_path: Path) -> Path:
    df = pd.DataFrame([
        {"id": "a", "prompt": "P1", "answer": "cat", "category": "cipher"},
        {"id": "b", "prompt": "P2", "answer": "dog", "category": "cipher"},
        {"id": "c", "prompt": "P3", "answer": "00001111", "category": "bit_manipulation"},
    ])
    p = tmp_path / "train.parquet"
    df.to_parquet(p, index=False)
    return p


def test_format_row_appends_boxed_answer():
    row = {"prompt": "What is 2+2?", "answer": "4"}
    out = train_sft.format_row(row)
    assert out["text"].startswith("What is 2+2?")
    assert "\\boxed{4}" in out["text"]


def test_load_config_round_trips(tmp_path):
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("""
exp_id: test_exp
model: nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
data: {tmp_dir}/train.parquet
output_dir: {tmp_dir}/runs/test_exp
lora:
  r: 32
  alpha: 64
  target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]
training:
  num_train_epochs: 1
  per_device_train_batch_size: 2
  learning_rate: 0.0002
  gradient_accumulation_steps: 4
  warmup_ratio: 0.05
  seed: 42
""".format(tmp_dir=str(tmp_path)))
    cfg = train_sft.load_config(cfg_path)
    assert cfg.exp_id == "test_exp"
    assert cfg.lora.r == 32
    assert cfg.lora.alpha == 64
    assert "q_proj" in cfg.lora.target_modules


def test_build_dataset_columns(tmp_path):
    train_p = _make_train_data(tmp_path)
    ds = train_sft.build_dataset(train_p)
    assert len(ds) == 3
    assert "text" in ds.column_names
    assert "\\boxed{cat}" in ds[0]["text"]
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest all_hard_categories_plan/tests/test_train_sft.py -v
```

Expected: ImportError.

- [ ] **Step 3: Implement the train_sft module**

Create `all_hard_categories_plan/ahc/train_sft.py`:

```python
"""TRL SFTTrainer wrapper, single YAML config -> adapter directory.

Locked defaults from the spec: rank=32, all-linear targets, alpha=64.
The YAML can override but the runner emits a warning if rank > 32.
"""
from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass, field, asdict
from pathlib import Path

import pandas as pd
import yaml
from datasets import Dataset


_LOG = logging.getLogger("ahc.train_sft")
_LOCKED_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


@dataclass
class LoRAConfig:
    r: int = 32
    alpha: int = 64
    dropout: float = 0.05
    target_modules: list[str] = field(default_factory=lambda: list(_LOCKED_TARGETS))


@dataclass
class TrainingConfig:
    num_train_epochs: int = 1
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.05
    logging_steps: int = 10
    save_steps: int = 200
    seed: int = 42
    bf16: bool = True
    max_seq_length: int = 4096


@dataclass
class Config:
    exp_id: str
    model: str
    data: Path
    output_dir: Path
    lora: LoRAConfig
    training: TrainingConfig


def load_config(path: Path) -> Config:
    raw = yaml.safe_load(Path(path).read_text())
    lora = LoRAConfig(**raw.get("lora", {}))
    training = TrainingConfig(**raw.get("training", {}))
    if lora.r > 32:
        _LOG.warning("LoRA rank=%d exceeds Kaggle cap of 32; submission cannot use this adapter.", lora.r)
    return Config(
        exp_id=raw["exp_id"],
        model=raw["model"],
        data=Path(raw["data"]),
        output_dir=Path(raw["output_dir"]),
        lora=lora,
        training=training,
    )


def format_row(row: dict) -> dict:
    """Format one (prompt, answer) row into a single 'text' field for SFT.

    The model is taught to emit `Therefore, the final answer is \\boxed{<answer>}.`
    after the prompt — matching the inference-time suffix protocol.
    """
    text = (
        f"{row['prompt']}\n\n"
        f"Therefore, the final answer is \\boxed{{{row['answer']}}}."
    )
    return {"text": text}


def build_dataset(data_path: Path) -> Dataset:
    df = pd.read_parquet(data_path)
    ds = Dataset.from_pandas(df[["prompt", "answer"]])
    return ds.map(format_row, remove_columns=ds.column_names)


def train(cfg: Config) -> Path:
    """Run SFT training. Returns the adapter output directory."""
    # Lazy imports — these load CUDA + heavy deps
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    (cfg.output_dir / "config.yaml").write_text(yaml.safe_dump(asdict(cfg), sort_keys=False))

    tok = AutoTokenizer.from_pretrained(cfg.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    mdl = AutoModelForCausalLM.from_pretrained(
        cfg.model,
        torch_dtype=torch.bfloat16 if cfg.training.bf16 else torch.float32,
        device_map="auto",
        trust_remote_code=True,
    )
    peft_cfg = LoraConfig(
        r=cfg.lora.r,
        lora_alpha=cfg.lora.alpha,
        lora_dropout=cfg.lora.dropout,
        target_modules=cfg.lora.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    mdl = get_peft_model(mdl, peft_cfg)
    mdl.print_trainable_parameters()

    ds = build_dataset(cfg.data)

    sft_cfg = SFTConfig(
        output_dir=str(cfg.output_dir / "checkpoints"),
        num_train_epochs=cfg.training.num_train_epochs,
        per_device_train_batch_size=cfg.training.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.training.gradient_accumulation_steps,
        learning_rate=cfg.training.learning_rate,
        warmup_ratio=cfg.training.warmup_ratio,
        logging_steps=cfg.training.logging_steps,
        save_steps=cfg.training.save_steps,
        seed=cfg.training.seed,
        bf16=cfg.training.bf16,
        max_seq_length=cfg.training.max_seq_length,
        report_to="none",
        dataset_text_field="text",
    )
    trainer = SFTTrainer(model=mdl, args=sft_cfg, train_dataset=ds, processing_class=tok)
    trainer.train()
    adapter_dir = cfg.output_dir / "adapter"
    trainer.save_model(str(adapter_dir))
    tok.save_pretrained(str(adapter_dir))
    return adapter_dir


def main():
    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = train(cfg)
    print(json.dumps({"adapter": str(out)}))


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest all_hard_categories_plan/tests/test_train_sft.py -v
```

Expected: 3 passed. (Tests do not invoke `train()` — that requires GPU and is exercised by axis jobs.)

- [ ] **Step 5: Add yaml dep if missing**

```bash
uv run python -c "import yaml" 2>&1 | head -3
```

If this errors, add `pyyaml>=6.0` to `pyproject.toml` `dependencies`, then `uv sync --extra dev`. Re-run pytest above.

- [ ] **Step 6: Commit**

```bash
git add all_hard_categories_plan/ahc/train_sft.py all_hard_categories_plan/tests/test_train_sft.py pyproject.toml uv.lock
git commit -m "$(cat <<'EOF'
ahc: F7 train_sft.py — TRL SFTTrainer wrapper driven by YAML

Single-config trainer: load YAML -> Config dataclass -> dataset format
-> PEFT LoRA (rank=32, all-linear, alpha=64 locked defaults) -> SFTTrainer
-> save adapter dir + config.yaml + train logs. Tests cover non-GPU surface
(config parse, format_row, build_dataset).

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 15: `star.py` + `raft.py` — rejection-sampling helpers

**Files:**
- Create: `all_hard_categories_plan/ahc/star.py`
- Create: `all_hard_categories_plan/ahc/raft.py`
- Create: `all_hard_categories_plan/tests/test_star.py`
- Create: `all_hard_categories_plan/tests/test_raft.py`

`star.py` — STaR self-distillation loop: for each prompt, run K samples through a callable `generate_fn`, run a callable `verifier_fn`, keep positives. Adds rationalisation: for prompts where no sample passes, optionally re-prompt with the gold answer included (controlled by `rationalise=True`).

`raft.py` — Rejection sampling Fine-Tuning: simpler — same K-sample loop without rationalisation, used to enrich the SFT pool with the model's own correct outputs.

Both are pure functions over callables so they're trivially testable with no GPU.

- [ ] **Step 1: Write the failing tests**

Create `all_hard_categories_plan/tests/test_star.py`:

```python
"""Tests for ahc.star (STaR rejection-sampling loop)."""
from all_hard_categories_plan.ahc import star


def test_star_keeps_only_positive_samples():
    # generate_fn returns K candidates per prompt; verifier_fn says which match
    def gen(prompt, k):
        return [f"{prompt}-cand-{i}" for i in range(k)]

    def verify(prompt, candidate):
        return candidate.endswith("-2")  # only candidate index 2 is correct

    rows = [{"id": "a", "prompt": "p1", "answer": "X"}, {"id": "b", "prompt": "p2", "answer": "Y"}]
    positives = star.run(rows, generate_fn=gen, verifier_fn=verify, k=4)
    assert len(positives) == 2
    assert all(p["candidate"].endswith("-2") for p in positives)
    assert all("rationalised" in p for p in positives)


def test_star_rationalises_when_no_sample_passes():
    def gen(prompt, k):
        if "rationalise:" in prompt:
            return [f"{prompt}-with-gold"]
        return [f"{prompt}-bad-{i}" for i in range(k)]

    def verify(prompt, candidate):
        return "with-gold" in candidate

    rows = [{"id": "x", "prompt": "p", "answer": "A"}]
    positives = star.run(rows, generate_fn=gen, verifier_fn=verify, k=3, rationalise=True)
    assert len(positives) == 1
    assert positives[0]["rationalised"] is True
```

Create `all_hard_categories_plan/tests/test_raft.py`:

```python
"""Tests for ahc.raft (rejection-sampling fine-tune helper)."""
from all_hard_categories_plan.ahc import raft


def test_raft_keeps_first_positive_per_prompt():
    def gen(prompt, k):
        return [f"{prompt}-c{i}" for i in range(k)]

    def verify(prompt, candidate):
        return candidate.endswith("-c1") or candidate.endswith("-c3")

    rows = [{"id": "1", "prompt": "p", "answer": "A"}]
    out = raft.run(rows, generate_fn=gen, verifier_fn=verify, k=4)
    assert len(out) == 1
    assert out[0]["candidate"].endswith("-c1")  # first positive wins


def test_raft_drops_prompt_when_no_positive():
    def gen(prompt, k):
        return [f"{prompt}-c{i}" for i in range(k)]

    def verify(prompt, candidate):
        return False

    rows = [{"id": "1", "prompt": "p", "answer": "A"}, {"id": "2", "prompt": "q", "answer": "B"}]
    out = raft.run(rows, generate_fn=gen, verifier_fn=verify, k=3)
    assert out == []
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
uv run pytest all_hard_categories_plan/tests/test_star.py all_hard_categories_plan/tests/test_raft.py -v
```

Expected: ImportError on both.

- [ ] **Step 3: Implement star.py**

Create `all_hard_categories_plan/ahc/star.py`:

```python
"""STaR (Self-Taught Reasoner) loop helper.

Pure-function over callables:
  generate_fn(prompt: str, k: int) -> list[str]    # K samples per prompt
  verifier_fn(prompt: str, candidate: str) -> bool # ground-truth check

For each row:
  1. Call generate_fn(prompt, k); keep all candidates that verifier_fn passes.
  2. If none pass AND rationalise=True, prepend a gold-answer hint to the
     prompt ("rationalise: <prompt> [gold=<answer>]") and try once more;
     accept the result as a 'rationalised positive'.

Returns a flat list of positive examples with the candidate, source row,
and a `rationalised: bool` flag. Used by axis B2 (STaR self-distill).
"""
from __future__ import annotations

from typing import Callable


def _rationalise_prompt(prompt: str, answer: str) -> str:
    return f"rationalise: {prompt} [gold={answer}]"


def run(
    rows: list[dict],
    generate_fn: Callable[[str, int], list[str]],
    verifier_fn: Callable[[str, str], bool],
    k: int = 8,
    rationalise: bool = False,
) -> list[dict]:
    positives: list[dict] = []
    for row in rows:
        prompt, answer = row["prompt"], row["answer"]
        cands = generate_fn(prompt, k)
        any_pass = False
        for c in cands:
            if verifier_fn(prompt, c):
                positives.append({
                    "id": row["id"],
                    "prompt": prompt,
                    "answer": answer,
                    "candidate": c,
                    "rationalised": False,
                })
                any_pass = True
        if not any_pass and rationalise:
            r_prompt = _rationalise_prompt(prompt, answer)
            r_cands = generate_fn(r_prompt, 1)
            for c in r_cands:
                if verifier_fn(r_prompt, c) or verifier_fn(prompt, c):
                    positives.append({
                        "id": row["id"],
                        "prompt": prompt,
                        "answer": answer,
                        "candidate": c,
                        "rationalised": True,
                    })
                    break
    return positives
```

- [ ] **Step 4: Implement raft.py**

Create `all_hard_categories_plan/ahc/raft.py`:

```python
"""RAFT (Rejection-sampling Fine-Tune) helper.

For each prompt, sample K candidates and keep only the FIRST one that the
verifier passes. Drops prompts where no sample passes. Used by axis B3.
"""
from __future__ import annotations

from typing import Callable


def run(
    rows: list[dict],
    generate_fn: Callable[[str, int], list[str]],
    verifier_fn: Callable[[str, str], bool],
    k: int = 8,
) -> list[dict]:
    out: list[dict] = []
    for row in rows:
        prompt, answer = row["prompt"], row["answer"]
        for c in generate_fn(prompt, k):
            if verifier_fn(prompt, c):
                out.append({"id": row["id"], "prompt": prompt, "answer": answer, "candidate": c})
                break
    return out
```

- [ ] **Step 5: Run tests to verify they pass**

```bash
uv run pytest all_hard_categories_plan/tests/test_star.py all_hard_categories_plan/tests/test_raft.py -v
```

Expected: 4 passed.

- [ ] **Step 6: Commit**

```bash
git add all_hard_categories_plan/ahc/star.py all_hard_categories_plan/ahc/raft.py all_hard_categories_plan/tests/test_star.py all_hard_categories_plan/tests/test_raft.py
git commit -m "$(cat <<'EOF'
ahc: F8 STaR + RAFT rejection-sampling helpers

Pure-function loops over generate_fn + verifier_fn. STaR keeps positive
candidates (with optional rationalisation re-prompt for hard rows); RAFT
keeps the first positive per row. Both decoupled from any backend so they
can plug into axis B2 (STaR) and B3 (RAFT) trivially.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Final Task 16: Run the full pytest suite + update README

**Files:**
- Modify: `all_hard_categories_plan/README.md`

- [ ] **Step 1: Run the full foundation pytest suite**

```bash
cd /Users/kd/Desktop/proj/kaggle/nemotron
uv run pytest all_hard_categories_plan/tests/ -v
```

Expected: all foundation tests pass — F1 categories (7), F2 splits (4), F3 verifiers (5+5+5+4=19), F4 generators (4+4+4+3=15), F5 score (11), F5 eval (2), F7 train_sft (3), F8 star+raft (4) = ~65 tests.

- [ ] **Step 2: Mark F0-F8 status in the README**

In `all_hard_categories_plan/README.md`, update the Status table:

```markdown
| F0 — Scaffold + spec + deps + JOB-TEMPLATE | ✅ done |
| F1 — categories.py + classifier reconciliation | ✅ done |
| F2 — splits.py (id-hash holdouts) | ✅ done |
| F3 — verifiers/ (4 modules) | ✅ done |
| F4 — generators/ (4 modules) | ✅ done |
| F5 — eval.py + score.py (HF/vLLM/Mock backends) | ✅ done |
| F6 — 4B baseline (no-LoRA) on 6 holdouts | 🔄 awaits JOB-AHC-001 approval |
| F7 — train_sft.py (TRL wrapper, single YAML config) | ✅ done |
| F8 — star.py + raft.py rejection-sampling helpers | ✅ done |
```

- [ ] **Step 3: Commit**

```bash
git add all_hard_categories_plan/README.md
git commit -m "$(cat <<'EOF'
ahc: foundation F0-F5, F7-F8 complete; F6 awaits JOB-AHC-001 approval

All foundation modules pass pytest (~65 tests). The single GPU job
(F6 = JOB-AHC-001) is queued and surfaces a 4B no-LoRA baseline on the
combined real holdout (1200 rows) and a 300-row synth holdout. Once
approved, runs unblock Group A-D axis experiments.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Self-Review (run inline before handoff)

**1. Spec coverage:**
- F1 categories.py — Task 1 ✓
- F2 splits.py — Task 2 ✓
- F3 verifiers (cipher, bit_manip, eq_numeric, cryptarithm) — Tasks 3-6 ✓
- F4 generators (cipher, bit_manip, eq_numeric, cryptarithm) — Tasks 7-10 ✓
- F5 eval.py + score.py — Tasks 11-12 ✓
- F6 baseline JOB-AHC-001 manifest — Task 13 ✓
- F7 train_sft.py — Task 14 ✓
- F8 star.py + raft.py — Task 15 ✓
- Final pytest + README update — Task 16 ✓
- Group A-D axes + Combination + 30B transfer: explicitly out of scope (separate plans)

**2. Placeholder scan:** No "TBD"/"TODO"/"implement later" placeholders in implementation code. Manifest result block uses `TBD` only for *to-be-filled-after-run* fields, which is the correct queue convention.

**3. Type consistency:**
- `_rule_vocabulary()` defined in `verifiers/eq_numeric.py` is reused by `verifiers/cryptarithm.py`, `generators/eq_numeric.py`, `generators/cryptarithm.py` — function name and signature consistent across all four sites.
- `verifiers.bit_manip._OPS`, `_apply_program`, `_to_bin8` referenced by `generators/bit_manip.py` — names consistent.
- `Category` enum values used as `str` everywhere (it's a `str, Enum`) — consistent.
- `extract_boxed`, `compare`, `score_split`, `wilson_ci` referenced from `score.py` by `eval.py` — consistent.
- `format_row`, `build_dataset`, `load_config`, `Config`, `LoRAConfig`, `TrainingConfig` in `train_sft.py` — consistent across tests + module + main().

No issues found. Plan ready for execution handoff.

---

## Execution Handoff

Plan complete and saved to [`docs/superpowers/plans/2026-05-15-all-hard-categories-foundation.md`](.). Two execution options:

**1. Subagent-Driven (recommended)** — Dispatch one fresh sub-agent per task (16 sub-agents total), review between tasks, fast iteration. Tasks 3-6 (verifiers) and 7-10 (generators) can fan out in parallel after Task 2 completes; Tasks 11-12 (score/eval) and 14-15 (train_sft, star/raft) parallelize after Task 10.

**2. Inline Execution** — Execute all tasks in this session using executing-plans, batch with checkpoints for review.
