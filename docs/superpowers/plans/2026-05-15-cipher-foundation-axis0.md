# Cipher Initiative — Foundation + Axis 0 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the shared infrastructure (eval harness, synthetic generator, verifier, queue tooling, 4B inference wrapper) and complete Axis 0 (baseline + failure forensics + Axis-0 sub-task probes), producing the gating numbers that every subsequent axis is measured against.

**Architecture:** All artifacts live under `cipher_plan/`. Code is plain Python under `cipher_plan/eval/` and `cipher_plan/data/`; tests live under `cipher_plan/tests/`. GPU work is queued as markdown manifests under `cipher_plan/queue/`. Per-axis plans (Axes 1–7) are written **after** this plan completes, informed by Axis 0's findings.

**Tech Stack:** Python 3.11 via `uv`, pytest, pandas, vLLM (already in pyproject), Nemotron-3-Nano-30B-A3B-BF16 (already on home server), Nemotron-3-Nano-4B (proxy; existence to be confirmed by Task 9), tmux for long-running jobs.

---

## File Structure

```
cipher_plan/
├── data/
│   ├── __init__.py
│   ├── verifier.py          # decode(ciphertext, σ) → plaintext + verify()
│   └── generator.py         # generate cipher problems
├── eval/
│   ├── __init__.py
│   ├── split.py             # deterministic id-hash held-out split
│   ├── score.py             # \boxed{} extraction + Wilson CI scorer
│   ├── held_out_real.csv    # 200–300 frozen real cipher problems
│   ├── synthetic_eval.csv   # 500 generated, 5 difficulty bins
│   └── results/             # one JSON per (model, adapter, eval_set)
├── inference/
│   ├── __init__.py
│   └── run_inference.py     # vLLM wrapper mirroring Kaggle inference params
├── queue/                   # job manifests (see spec)
├── scripts/
│   └── queue.py             # CLI: list, show, approve, reject, complete
├── tests/
│   ├── test_verifier.py
│   ├── test_generator.py
│   ├── test_split.py
│   ├── test_score.py
│   └── test_queue.py
├── axes/
│   └── 00_baseline/
│       ├── data_profile.md         # train data shape (Task 1 output)
│       ├── tokenizer_probe.md      # Task 7 output
│       ├── kaggle_inference_protocol.md  # Task 8 output
│       ├── model_choice.md         # Task 9 output
│       ├── grpo_compat.md          # Task 10 output
│       ├── baseline_4b.json        # Task 11 output
│       ├── baseline_30b.json       # Task 12 output
│       └── failure_taxonomy.md     # Task 13 output
└── README.md                # initiative tracker (already exists)
```

---

### Task 1: Data exploration — profile real cipher problems

Understand the data we are training on and evaluating against. Output drives every subsequent design choice (vocab for generator, length bins for synthetic eval, expected token counts).

**Files:**
- Create: `cipher_plan/axes/00_baseline/data_profile.md`
- Create: `cipher_plan/scripts/profile_cipher_data.py`

- [ ] **Step 1: Write the profiling script**

```python
# cipher_plan/scripts/profile_cipher_data.py
"""Profile cipher problems in train.csv: lengths, vocab, demo counts.

Reads train.csv + train_categories.csv, filters category=cipher,
emits markdown summary to stdout.
"""
from __future__ import annotations

import csv
import re
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
csv.field_size_limit(sys.maxsize)

DEMO_LINE = re.compile(r"^\s*([a-z ]+)\s*->\s*([a-z ]+)\s*$")
QUERY_LINE = re.compile(r"^Now,\s*decrypt\s*the following text:\s*(.*)$", re.IGNORECASE)


def load_cipher_ids() -> set[str]:
    p = REPO / "dataset" / "train_categories.csv"
    with p.open() as f:
        r = csv.DictReader(f)
        return {row["id"] for row in r if row["category"] == "cipher"}


def parse_problem(prompt: str) -> dict:
    demos: list[tuple[str, str]] = []
    query: str | None = None
    for line in prompt.splitlines():
        m = DEMO_LINE.match(line)
        if m:
            demos.append((m.group(1).strip(), m.group(2).strip()))
            continue
        m = QUERY_LINE.match(line)
        if m:
            query = m.group(1).strip()
    return {"demos": demos, "query": query}


def main() -> None:
    cipher_ids = load_cipher_ids()
    p = REPO / "dataset" / "train.csv"
    n_total = 0
    demo_counts: Counter[int] = Counter()
    query_word_lens: list[int] = []
    query_char_lens: list[int] = []
    plaintext_vocab: Counter[str] = Counter()
    answer_word_lens: list[int] = []
    n_parse_fail = 0
    with p.open() as f:
        r = csv.DictReader(f)
        for row in r:
            if row["id"] not in cipher_ids:
                continue
            n_total += 1
            parsed = parse_problem(row["prompt"])
            if parsed["query"] is None or not parsed["demos"]:
                n_parse_fail += 1
                continue
            demo_counts[len(parsed["demos"])] += 1
            query_words = parsed["query"].split()
            query_word_lens.append(len(query_words))
            query_char_lens.append(len(parsed["query"]))
            for _, pt in parsed["demos"]:
                for w in pt.split():
                    plaintext_vocab[w] += 1
            ans_words = row["answer"].split()
            answer_word_lens.append(len(ans_words))

    def pct(xs: list[int], q: float) -> int:
        if not xs:
            return 0
        xs = sorted(xs)
        return xs[min(int(q * len(xs)), len(xs) - 1)]

    out_lines = [
        "# Cipher data profile (train.csv subset)",
        "",
        f"- total cipher problems: {n_total}",
        f"- parse failures (no demos or no query): {n_parse_fail}",
        "",
        "## Demo count per problem",
        "",
    ]
    for k in sorted(demo_counts):
        out_lines.append(f"- {k} demos: {demo_counts[k]}")
    out_lines.extend([
        "",
        "## Query length (words)",
        f"- p10/p50/p90: {pct(query_word_lens, 0.10)} / {pct(query_word_lens, 0.50)} / {pct(query_word_lens, 0.90)}",
        f"- max: {max(query_word_lens) if query_word_lens else 0}",
        "",
        "## Query length (chars)",
        f"- p10/p50/p90: {pct(query_char_lens, 0.10)} / {pct(query_char_lens, 0.50)} / {pct(query_char_lens, 0.90)}",
        f"- max: {max(query_char_lens) if query_char_lens else 0}",
        "",
        "## Answer length (words)",
        f"- p10/p50/p90: {pct(answer_word_lens, 0.10)} / {pct(answer_word_lens, 0.50)} / {pct(answer_word_lens, 0.90)}",
        "",
        f"## Plaintext vocab size: {len(plaintext_vocab)} unique words",
        "",
        "## Top 30 plaintext words",
        "",
    ])
    for w, c in plaintext_vocab.most_common(30):
        out_lines.append(f"- {w}: {c}")
    print("\n".join(out_lines))


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run the profile and write the output file**

```bash
uv run cipher_plan/scripts/profile_cipher_data.py > cipher_plan/axes/00_baseline/data_profile.md
```

Expected: file has total count near 1576, demo counts distribution, length percentiles, plaintext vocab top-30 listing.

- [ ] **Step 3: Inspect manually and confirm assumptions**

Open `cipher_plan/axes/00_baseline/data_profile.md`. Confirm:
- demo count is ~5 for the vast majority (the spec assumed 5)
- query word length p90 is small (≤ 5 expected)
- plaintext vocab is Wonderland-themed nouns/verbs

If demo count distribution is more varied than expected, note it in `cipher_plan/axes/00_baseline/notes.md` — this changes Axis 3 generator's `demo_count` parameter range.

- [ ] **Step 4: Commit**

```bash
git add cipher_plan/scripts/profile_cipher_data.py cipher_plan/axes/00_baseline/data_profile.md
git commit -m "cipher: profile real cipher problems"
```

---

### Task 2: Cipher verifier + generator with TDD

The verifier is the deterministic ground-truth function: given σ and a ciphertext, it returns the plaintext. This is the rule-based reward for RL and the correctness check for synthetic data generation. The generator produces (σ, plaintext, ciphertext) triples in the exact `train.csv` prompt format.

**Files:**
- Create: `cipher_plan/data/__init__.py`
- Create: `cipher_plan/data/verifier.py`
- Create: `cipher_plan/data/generator.py`
- Create: `cipher_plan/tests/__init__.py`
- Create: `cipher_plan/tests/test_verifier.py`
- Create: `cipher_plan/tests/test_generator.py`

- [ ] **Step 1: Write `tests/test_verifier.py` (failing)**

```python
# cipher_plan/tests/test_verifier.py
from cipher_plan.data.verifier import apply_substitution, build_substitution, verify


def test_identity_substitution_roundtrip():
    sigma = {c: c for c in "abcdefghijklmnopqrstuvwxyz"}
    assert apply_substitution("the dragon", sigma) == "the dragon"


def test_simple_substitution():
    sigma = {"a": "x", "b": "y"}
    assert apply_substitution("ab", sigma) == "xy"


def test_spaces_preserved():
    sigma = {"a": "z", "b": "y", "c": "x"}
    assert apply_substitution("a bc", sigma) == "z yx"


def test_verify_correct():
    sigma = {c: c for c in "abcdefghijklmnopqrstuvwxyz"}
    sigma["c"] = "p"
    sigma["a"] = "w"
    sigma["t"] = "b"
    # apply σ to plain "cat" yields cipher "pwb"; verify reverses it
    assert verify("pwb", sigma, "cat") is True


def test_verify_incorrect():
    sigma = {c: c for c in "abcdefghijklmnopqrstuvwxyz"}
    sigma["c"] = "p"
    assert verify("pwb", sigma, "wrong") is False


def test_build_substitution_is_bijection():
    sigma = build_substitution(seed=42)
    assert len(set(sigma.values())) == 26
    assert set(sigma.keys()) == set("abcdefghijklmnopqrstuvwxyz")
    assert set(sigma.values()) == set("abcdefghijklmnopqrstuvwxyz")
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
cd /Users/kd/Desktop/proj/kaggle/nemotron
uv run pytest cipher_plan/tests/test_verifier.py -v
```

Expected: ImportError (module doesn't exist yet).

- [ ] **Step 3: Implement `data/verifier.py`**

```python
# cipher_plan/data/verifier.py
"""Substitution-cipher verifier.

σ is a dict mapping lowercase letter -> lowercase letter (a bijection on a-z).
apply_substitution(text, σ) maps each letter of text through σ; spaces and
non-letter chars pass through unchanged.

verify(ciphertext, σ, expected_plain) returns True iff applying σ⁻¹ to the
ciphertext yields expected_plain — i.e., the cipher decrypts correctly.
"""
from __future__ import annotations

import random
import string

ALPHA = string.ascii_lowercase


def build_substitution(seed: int) -> dict[str, str]:
    """Sample a uniformly random bijection σ: a-z → a-z."""
    rng = random.Random(seed)
    letters = list(ALPHA)
    shuffled = letters[:]
    rng.shuffle(shuffled)
    return dict(zip(letters, shuffled))


def apply_substitution(text: str, sigma: dict[str, str]) -> str:
    """Apply σ letter-by-letter to text. Non-letter chars pass through."""
    return "".join(sigma.get(c, c) for c in text)


def invert(sigma: dict[str, str]) -> dict[str, str]:
    """Return σ⁻¹."""
    return {v: k for k, v in sigma.items()}


def verify(ciphertext: str, sigma: dict[str, str], expected_plain: str) -> bool:
    """Return True iff encrypting expected_plain with σ yields ciphertext.

    Equivalently: decrypts ciphertext with σ⁻¹ and compares to expected_plain
    (for bijective σ both formulations are identical; this form is always
    well-defined even when σ is not a bijection).
    """
    return apply_substitution(expected_plain, sigma) == ciphertext
```

- [ ] **Step 4: Run verifier tests, confirm pass**

```bash
uv run pytest cipher_plan/tests/test_verifier.py -v
```

Expected: 6 passed.

- [ ] **Step 5: Write `tests/test_generator.py` (failing)**

```python
# cipher_plan/tests/test_generator.py
import re

from cipher_plan.data.generator import generate_problem
from cipher_plan.data.verifier import apply_substitution, build_substitution


def test_generated_problem_has_prompt_and_answer():
    p = generate_problem(seed=0, n_demos=5, query_words=3, vocab=["the", "cat", "imagines", "book"])
    assert "prompt" in p and "answer" in p and "sigma" in p
    assert "In Alice's Wonderland" in p["prompt"]


def test_generated_demo_lines_roundtrip():
    p = generate_problem(seed=1, n_demos=5, query_words=2, vocab=["the", "cat", "imagines", "book", "dragon"])
    sigma = p["sigma"]
    # extract demo lines from prompt and verify each
    demo_re = re.compile(r"^([a-z ]+)\s*->\s*([a-z ]+)$", re.MULTILINE)
    for ct, pt in demo_re.findall(p["prompt"]):
        ct, pt = ct.strip(), pt.strip()
        assert apply_substitution(pt, sigma) == ct, f"demo σ mismatch: {pt!r}->{ct!r}"


def test_generated_answer_matches_query_decrypt():
    p = generate_problem(seed=2, n_demos=5, query_words=2, vocab=["the", "cat", "imagines", "book", "dragon"])
    # extract query line (the line after "Now, decrypt the following text:")
    m = re.search(r"Now, decrypt the following text:\s*(.*)$", p["prompt"], re.IGNORECASE)
    assert m, "query line missing"
    ciphertext = m.group(1).strip()
    sigma = p["sigma"]
    # the answer should be the decryption of the ciphertext under σ
    inv = {v: k for k, v in sigma.items()}
    assert apply_substitution(ciphertext, inv) == p["answer"]


def test_generator_is_deterministic_with_seed():
    p1 = generate_problem(seed=99, n_demos=5, query_words=2, vocab=["a", "b", "c", "d", "e"])
    p2 = generate_problem(seed=99, n_demos=5, query_words=2, vocab=["a", "b", "c", "d", "e"])
    assert p1 == p2
```

- [ ] **Step 6: Run generator tests, confirm they fail**

```bash
uv run pytest cipher_plan/tests/test_generator.py -v
```

Expected: ImportError or AttributeError.

- [ ] **Step 7: Implement `data/generator.py`**

```python
# cipher_plan/data/generator.py
"""Generate substitution-cipher problems in the train.csv prompt format.

A generated problem is dict with keys:
  - "prompt": exact-format prompt string (matching real train.csv cipher problems)
  - "answer": ground-truth plaintext of the query
  - "sigma":  bijection σ used (dict letter→letter)
  - "demos":  list of (ciphertext, plaintext) pairs used in the prompt
"""
from __future__ import annotations

import random

from .verifier import apply_substitution, build_substitution

PROMPT_HEADER = "In Alice's Wonderland, secret encryption rules are used on text. Here are some examples:"
PROMPT_QUERY = "Now, decrypt the following text:"


def generate_problem(
    *,
    seed: int,
    n_demos: int,
    query_words: int,
    vocab: list[str],
) -> dict:
    """Generate a single cipher problem with a Wonderland-style prompt."""
    rng = random.Random(seed)
    sigma = build_substitution(seed=seed + 7919)  # decoupled stream from word sampling

    def sample_phrase(n_words: int) -> str:
        return " ".join(rng.choice(vocab) for _ in range(n_words))

    # Sample n_demos demos with 3–5 plaintext words each
    demos: list[tuple[str, str]] = []
    for _ in range(n_demos):
        words = rng.randint(3, 5)
        plain = sample_phrase(words)
        cipher = apply_substitution(plain, sigma)
        demos.append((cipher, plain))

    # Sample the query plaintext, then encrypt it
    query_plain = sample_phrase(query_words)
    query_cipher = apply_substitution(query_plain, sigma)

    demo_lines = "\n".join(f"{c} -> {p}" for c, p in demos)
    prompt = f"{PROMPT_HEADER}\n{demo_lines}\n{PROMPT_QUERY} {query_cipher}"

    return {
        "prompt": prompt,
        "answer": query_plain,
        "sigma": sigma,
        "demos": demos,
    }
```

- [ ] **Step 8: Create empty `__init__.py` files and run all generator tests**

```bash
touch cipher_plan/data/__init__.py cipher_plan/tests/__init__.py
uv run pytest cipher_plan/tests/test_verifier.py cipher_plan/tests/test_generator.py -v
```

Expected: all tests pass.

- [ ] **Step 9: Commit**

```bash
git add cipher_plan/data/ cipher_plan/tests/test_verifier.py cipher_plan/tests/test_generator.py cipher_plan/tests/__init__.py
git commit -m "cipher: add verifier + generator with TDD"
```

---

### Task 3: Held-out split + scorer with TDD

The held-out split is a deterministic id-hash partition of `train_categories.csv` cipher problems. The scorer extracts `\boxed{}` content and reports accuracy with a Wilson 95% CI.

**Files:**
- Create: `cipher_plan/eval/__init__.py`
- Create: `cipher_plan/eval/split.py`
- Create: `cipher_plan/eval/score.py`
- Create: `cipher_plan/tests/test_split.py`
- Create: `cipher_plan/tests/test_score.py`

- [ ] **Step 1: Write `tests/test_split.py` (failing)**

```python
# cipher_plan/tests/test_split.py
from cipher_plan.eval.split import is_held_out, partition_ids


def test_is_held_out_deterministic():
    # last 2 hex chars in [00..1f] => held-out (12.5% slice)
    assert is_held_out("aaaaaa00") is True
    assert is_held_out("aaaaaa1f") is True
    assert is_held_out("aaaaaa20") is False
    assert is_held_out("aaaaaaff") is False


def test_partition_disjoint_and_complete():
    ids = [f"{i:08x}" for i in range(1000)]
    held, train = partition_ids(ids)
    assert set(held).isdisjoint(set(train))
    assert set(held) | set(train) == set(ids)


def test_held_out_slice_size_reasonable():
    ids = [f"{i:08x}" for i in range(10_000)]
    held, train = partition_ids(ids)
    # roughly 12.5% (32/256)
    assert 0.10 * len(ids) < len(held) < 0.15 * len(ids)
```

- [ ] **Step 2: Run tests, confirm failure**

```bash
uv run pytest cipher_plan/tests/test_split.py -v
```

Expected: ImportError.

- [ ] **Step 3: Implement `eval/split.py`**

```python
# cipher_plan/eval/split.py
"""Deterministic id-hash held-out split for cipher problems.

Convention: an id whose last 2 hex chars are in [00..1f] is held out (~12.5% slice).
This is a pure function of the id; no randomness, fully reproducible.
"""
from __future__ import annotations


def is_held_out(problem_id: str) -> bool:
    """True iff the id's last 2 hex chars indicate held-out membership."""
    tail = problem_id.strip().lower()[-2:]
    try:
        return int(tail, 16) < 0x20
    except ValueError:
        return False


def partition_ids(ids: list[str]) -> tuple[list[str], list[str]]:
    """Return (held_out_ids, train_ids), preserving order."""
    held = [i for i in ids if is_held_out(i)]
    train = [i for i in ids if not is_held_out(i)]
    return held, train
```

- [ ] **Step 4: Run split tests, confirm pass**

```bash
uv run pytest cipher_plan/tests/test_split.py -v
```

Expected: 3 passed.

- [ ] **Step 5: Write `tests/test_score.py` (failing)**

```python
# cipher_plan/tests/test_score.py
from cipher_plan.eval.score import (
    extract_boxed,
    score_predictions,
    wilson_ci_lower,
)


def test_extract_boxed_simple():
    assert extract_boxed(r"\boxed{cat imagines book}") == "cat imagines book"


def test_extract_boxed_with_text_around():
    assert (
        extract_boxed(r"Step 1: think... Final answer: \boxed{the wise bird reads}")
        == "the wise bird reads"
    )


def test_extract_boxed_nested_braces_not_supported_returns_outer_balanced():
    # Plain expectation: \boxed{...} with NO nested braces.
    assert extract_boxed(r"\boxed{abc}") == "abc"


def test_extract_boxed_missing_falls_back_to_last_quoted_phrase():
    # No \boxed → fall back to last "quoted" text on its own line.
    text = 'My answer is "cat imagines book"'
    assert extract_boxed(text) == "cat imagines book"


def test_extract_boxed_none_returns_none():
    assert extract_boxed("no answer here") is None


def test_score_predictions_all_correct():
    preds = [
        {"id": "a", "prediction": r"\boxed{cat}", "answer": "cat"},
        {"id": "b", "prediction": r"\boxed{dog}", "answer": "dog"},
    ]
    r = score_predictions(preds)
    assert r["n"] == 2 and r["n_correct"] == 2 and r["accuracy"] == 1.0


def test_score_predictions_mixed():
    preds = [
        {"id": "a", "prediction": r"\boxed{cat}", "answer": "cat"},
        {"id": "b", "prediction": r"\boxed{wrong}", "answer": "dog"},
    ]
    r = score_predictions(preds)
    assert r["n"] == 2 and r["n_correct"] == 1 and r["accuracy"] == 0.5
    assert "wilson_lower" in r and 0.0 <= r["wilson_lower"] <= 0.5


def test_wilson_lower_bound_monotone():
    # More correct -> higher lower bound at same n
    assert wilson_ci_lower(70, 100) < wilson_ci_lower(90, 100)


def test_score_refuses_overlap_with_training():
    preds = [{"id": "shared", "prediction": r"\boxed{x}", "answer": "x"}]
    train_ids = {"shared"}
    import pytest
    with pytest.raises(AssertionError):
        score_predictions(preds, training_ids=train_ids)
```

- [ ] **Step 6: Run score tests, confirm failure**

```bash
uv run pytest cipher_plan/tests/test_score.py -v
```

Expected: ImportError.

- [ ] **Step 7: Implement `eval/score.py`**

```python
# cipher_plan/eval/score.py
"""Score model predictions against cipher ground truth.

Mirrors Kaggle's evaluation:
  1. Extract \boxed{...} content from prediction.
  2. Fall back to last quoted phrase if no \boxed{}.
  3. Exact string match (after .strip()).
  4. Report accuracy + Wilson 95% CI.
"""
from __future__ import annotations

import math
import re
from collections.abc import Iterable

BOX_RE = re.compile(r"\\boxed\{([^{}]*)\}")
QUOTED_RE = re.compile(r'"([^"]+)"')


def extract_boxed(text: str) -> str | None:
    """Extract the LAST \\boxed{...} content (Kaggle picks the last one).

    If none found, fall back to the LAST quoted phrase. If neither, return None.
    """
    if text is None:
        return None
    boxes = BOX_RE.findall(text)
    if boxes:
        return boxes[-1].strip()
    quoted = QUOTED_RE.findall(text)
    if quoted:
        return quoted[-1].strip()
    return None


def wilson_ci_lower(k: int, n: int, z: float = 1.96) -> float:
    """Wilson score interval lower bound for proportion k/n at confidence z (default 95%)."""
    if n == 0:
        return 0.0
    phat = k / n
    denom = 1 + z * z / n
    centre = phat + z * z / (2 * n)
    half = z * math.sqrt((phat * (1 - phat) / n) + z * z / (4 * n * n))
    return max(0.0, (centre - half) / denom)


def score_predictions(
    predictions: Iterable[dict],
    training_ids: set[str] | None = None,
) -> dict:
    """Score a list of {id, prediction, answer} dicts.

    Refuses (asserts) to score if any prediction id is in training_ids — this
    enforces the no-leakage discipline from the design spec.
    """
    predictions = list(predictions)
    if training_ids is not None:
        ids = {p["id"] for p in predictions}
        overlap = ids & training_ids
        assert not overlap, f"Eval/train overlap: {sorted(overlap)[:5]}..."
    n = len(predictions)
    correct: list[dict] = []
    incorrect: list[dict] = []
    for p in predictions:
        extracted = extract_boxed(p["prediction"]) or ""
        ok = extracted.strip() == p["answer"].strip()
        record = {"id": p["id"], "extracted": extracted, "answer": p["answer"], "ok": ok}
        (correct if ok else incorrect).append(record)
    n_correct = len(correct)
    accuracy = (n_correct / n) if n else 0.0
    return {
        "n": n,
        "n_correct": n_correct,
        "accuracy": accuracy,
        "wilson_lower": wilson_ci_lower(n_correct, n),
        "wilson_upper": 1.0 - wilson_ci_lower(n - n_correct, n),
        "incorrect_ids": [r["id"] for r in incorrect],
        "details": correct + incorrect,
    }
```

- [ ] **Step 8: Run score tests**

```bash
touch cipher_plan/eval/__init__.py
uv run pytest cipher_plan/tests/test_score.py -v
```

Expected: 9 passed.

- [ ] **Step 9: Commit**

```bash
git add cipher_plan/eval/__init__.py cipher_plan/eval/split.py cipher_plan/eval/score.py cipher_plan/tests/test_split.py cipher_plan/tests/test_score.py
git commit -m "cipher: add held-out split + Wilson-CI scorer with TDD"
```

---

### Task 4: Build `held_out_real.csv` from train.csv cipher split

Materialize the frozen held-out evaluation set on disk so every experiment compares against the same problems.

**Files:**
- Create: `cipher_plan/scripts/build_held_out_real.py`
- Create: `cipher_plan/eval/held_out_real.csv` (output)

- [ ] **Step 1: Write the build script**

```python
# cipher_plan/scripts/build_held_out_real.py
"""Materialize the held-out cipher eval set as CSV.

Output columns: id, prompt, answer.
Selected by deterministic id-hash split (eval/split.py).
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
csv.field_size_limit(sys.maxsize)

# Imports work when running with `uv run python -m cipher_plan.scripts.build_held_out_real`
sys.path.insert(0, str(REPO))
from cipher_plan.eval.split import is_held_out  # noqa: E402


def load_cipher_ids() -> set[str]:
    p = REPO / "dataset" / "train_categories.csv"
    with p.open() as f:
        r = csv.DictReader(f)
        return {row["id"] for row in r if row["category"] == "cipher"}


def main() -> None:
    cipher_ids = load_cipher_ids()
    held_out_ids = {i for i in cipher_ids if is_held_out(i)}
    in_path = REPO / "dataset" / "train.csv"
    out_path = REPO / "cipher_plan" / "eval" / "held_out_real.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_written = 0
    with in_path.open() as fin, out_path.open("w", newline="") as fout:
        r = csv.DictReader(fin)
        w = csv.DictWriter(fout, fieldnames=["id", "prompt", "answer"])
        w.writeheader()
        for row in r:
            if row["id"] in held_out_ids:
                w.writerow({"id": row["id"], "prompt": row["prompt"], "answer": row["answer"]})
                n_written += 1
    print(f"Wrote {n_written} held-out cipher problems to {out_path}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run the build**

```bash
uv run python cipher_plan/scripts/build_held_out_real.py
```

Expected: prints "Wrote ~200 held-out cipher problems" (12.5% of ~1576 ≈ 197).

- [ ] **Step 3: Sanity-check the result**

```bash
wc -l cipher_plan/eval/held_out_real.csv
head -2 cipher_plan/eval/held_out_real.csv
```

Expected: line count ≈ 198 (1 header + ~197 rows), header is `id,prompt,answer`.

- [ ] **Step 4: Commit**

```bash
git add cipher_plan/scripts/build_held_out_real.py cipher_plan/eval/held_out_real.csv
git commit -m "cipher: materialize held_out_real.csv (~200 problems by id-hash)"
```

---

### Task 5: Synthetic eval set with difficulty bins

Generate 500 cipher problems stratified across 5 difficulty bins. Frozen for the project.

**Files:**
- Create: `cipher_plan/scripts/build_synthetic_eval.py`
- Create: `cipher_plan/eval/synthetic_eval.csv` (output, 500 rows)

- [ ] **Step 1: Write the build script**

```python
# cipher_plan/scripts/build_synthetic_eval.py
"""Generate the frozen synthetic cipher eval set (500 problems, 5 difficulty bins).

Bin definitions (n_demos, query_words, vocab_size):
  bin1: 5 demos, 2 query words, 30-word vocab  (easy)
  bin2: 5 demos, 3 query words, 50-word vocab  (medium-short)
  bin3: 5 demos, 5 query words, 80-word vocab  (long ciphertext)
  bin4: 3 demos, 3 query words, 80-word vocab  (fewer demos)
  bin5: 3 demos, 5 query words, 120-word vocab (hard: long + few demos + rich vocab)

100 problems per bin.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from cipher_plan.data.generator import generate_problem  # noqa: E402

# Wonderland vocab — seeded by the most common plaintext words in real cipher problems.
# After Task 1 produces data_profile.md, replace this list with the actual top-N words.
WONDERLAND_VOCAB = [
    "the", "cat", "dragon", "queen", "wizard", "secret", "princess", "mountain", "valley",
    "castle", "palace", "book", "mirror", "garden", "bird", "wise", "magical", "mysterious",
    "discovers", "reads", "imagines", "chases", "creates", "draws", "follows", "dreams",
    "near", "under", "inside", "into", "across", "beyond", "golden", "silver", "ancient",
    "hidden", "secret", "forest", "river", "door", "key", "rabbit", "hatter", "mouse",
    "student", "creates", "hatter", "princess", "wizard", "follows", "chases", "discovers",
    "magical", "golden", "wise", "secret", "ancient", "hidden", "mysterious",
]


BIN_CONFIGS = [
    {"name": "bin1", "n_demos": 5, "query_words": 2, "vocab_size": 30},
    {"name": "bin2", "n_demos": 5, "query_words": 3, "vocab_size": 50},
    {"name": "bin3", "n_demos": 5, "query_words": 5, "vocab_size": 80},
    {"name": "bin4", "n_demos": 3, "query_words": 3, "vocab_size": 80},
    {"name": "bin5", "n_demos": 3, "query_words": 5, "vocab_size": 120},
]
PROBLEMS_PER_BIN = 100


def main() -> None:
    out_path = REPO / "cipher_plan" / "eval" / "synthetic_eval.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as fout:
        w = csv.DictWriter(fout, fieldnames=["id", "bin", "prompt", "answer"])
        w.writeheader()
        for bin_idx, cfg in enumerate(BIN_CONFIGS):
            vocab = (WONDERLAND_VOCAB * 10)[: cfg["vocab_size"]]
            for k in range(PROBLEMS_PER_BIN):
                seed = bin_idx * 10_000 + k
                p = generate_problem(
                    seed=seed,
                    n_demos=cfg["n_demos"],
                    query_words=cfg["query_words"],
                    vocab=vocab,
                )
                problem_id = f"syn_{cfg['name']}_{k:03d}"
                w.writerow(
                    {
                        "id": problem_id,
                        "bin": cfg["name"],
                        "prompt": p["prompt"],
                        "answer": p["answer"],
                    }
                )
    print(f"Wrote 500 synthetic eval problems to {out_path}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run the build**

```bash
uv run python cipher_plan/scripts/build_synthetic_eval.py
```

Expected: prints "Wrote 500 synthetic eval problems".

- [ ] **Step 3: Sanity check**

```bash
wc -l cipher_plan/eval/synthetic_eval.csv
uv run python -c "
import csv
with open('cipher_plan/eval/synthetic_eval.csv') as f:
    rows = list(csv.DictReader(f))
print('Total:', len(rows))
from collections import Counter
print('Per bin:', Counter(r['bin'] for r in rows))
print('Sample prompt:'); print(rows[0]['prompt'])
print('Sample answer:', rows[0]['answer'])
"
```

Expected: 501 lines (header + 500), 100 each bin, prompt has "Wonderland" + demo lines + query line.

- [ ] **Step 4: Commit**

```bash
git add cipher_plan/scripts/build_synthetic_eval.py cipher_plan/eval/synthetic_eval.csv
git commit -m "cipher: synthetic eval set (500 problems, 5 difficulty bins)"
```

---

### Task 6: Queue tooling CLI

A small CLI to move job manifests between `pending/`, `approved/`, `running/`, `done/`, `rejected/` and to print a summary. Each transition `git add`s the change so the audit trail is preserved.

**Files:**
- Create: `cipher_plan/scripts/queue.py`
- Create: `cipher_plan/tests/test_queue.py`

- [ ] **Step 1: Write `tests/test_queue.py` (failing)**

```python
# cipher_plan/tests/test_queue.py
import shutil
from pathlib import Path

from cipher_plan.scripts.queue import list_jobs, move_job


def setup_tmp_queue(tmp_path: Path) -> Path:
    root = tmp_path / "queue"
    for d in ["pending", "approved", "running", "done", "rejected"]:
        (root / d).mkdir(parents=True)
    return root


def test_list_jobs_empty(tmp_path):
    root = setup_tmp_queue(tmp_path)
    assert list_jobs(root) == {"pending": [], "approved": [], "running": [], "done": [], "rejected": []}


def test_move_job_pending_to_approved(tmp_path):
    root = setup_tmp_queue(tmp_path)
    f = root / "pending" / "JOB-001.md"
    f.write_text("---\nid: JOB-001\n---\nHello\n")
    moved = move_job(root, "JOB-001", "approved")
    assert moved.exists()
    assert moved.parent.name == "approved"
    assert not f.exists()


def test_move_job_missing_raises(tmp_path):
    root = setup_tmp_queue(tmp_path)
    import pytest
    with pytest.raises(FileNotFoundError):
        move_job(root, "JOB-NOPE", "approved")


def test_move_job_with_reason_appends_to_file(tmp_path):
    root = setup_tmp_queue(tmp_path)
    f = root / "pending" / "JOB-002.md"
    f.write_text("---\nid: JOB-002\n---\n")
    moved = move_job(root, "JOB-002", "rejected", reason="generator quality test pending")
    body = moved.read_text()
    assert "rejection reason" in body.lower()
    assert "generator quality test pending" in body
```

- [ ] **Step 2: Run tests, confirm fail**

```bash
uv run pytest cipher_plan/tests/test_queue.py -v
```

Expected: ImportError.

- [ ] **Step 3: Implement `cipher_plan/scripts/queue.py`**

```python
# cipher_plan/scripts/queue.py
"""Queue CLI for cipher_plan GPU jobs.

Subcommands:
  list                       — show jobs in each state
  show JOB-ID                — print the manifest body
  approve JOB-ID             — pending -> approved
  reject  JOB-ID --reason X  — pending -> rejected (records reason in file)
  start   JOB-ID             — approved -> running
  done    JOB-ID --result X  — running  -> done (records result link in file)

Defaults to cipher_plan/queue/ relative to the repo root.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_QUEUE = REPO / "cipher_plan" / "queue"
STATES = ("pending", "approved", "running", "done", "rejected")


def list_jobs(root: Path) -> dict[str, list[str]]:
    return {s: sorted(p.name for p in (root / s).glob("JOB-*.md")) for s in STATES}


def _find_job(root: Path, job_id: str) -> Path:
    for s in STATES:
        cand = root / s / f"{job_id}.md"
        if cand.exists():
            return cand
    raise FileNotFoundError(f"{job_id} not found in {root}")


def move_job(root: Path, job_id: str, target_state: str, *, reason: str | None = None, result: str | None = None) -> Path:
    assert target_state in STATES, f"unknown state {target_state}"
    src = _find_job(root, job_id)
    dst = root / target_state / src.name
    if reason:
        with src.open("a") as f:
            f.write(f"\n\n## Rejection reason\n\n{reason}\n")
    if result:
        with src.open("a") as f:
            f.write(f"\n\n## Result\n\n{result}\n")
    shutil.move(str(src), str(dst))
    return dst


def _cmd_list(args, root: Path) -> int:
    j = list_jobs(root)
    for s in STATES:
        print(f"{s}:")
        for name in j[s]:
            print(f"  {name}")
    return 0


def _cmd_show(args, root: Path) -> int:
    path = _find_job(root, args.id)
    print(path.read_text())
    return 0


def _cmd_move(args, root: Path) -> int:
    target = args.target
    reason = getattr(args, "reason", None)
    result = getattr(args, "result", None)
    dst = move_job(root, args.id, target, reason=reason, result=result)
    print(f"moved {args.id} -> {dst}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="cipher_plan queue CLI")
    p.add_argument("--root", default=str(DEFAULT_QUEUE))
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list").set_defaults(func=_cmd_list)

    sp = sub.add_parser("show")
    sp.add_argument("id")
    sp.set_defaults(func=_cmd_show)

    for state in ("approve", "reject", "start", "done"):
        sp = sub.add_parser(state)
        sp.add_argument("id")
        sp.add_argument("--reason", default=None)
        sp.add_argument("--result", default=None)
        sp.set_defaults(
            func=_cmd_move,
            target={"approve": "approved", "reject": "rejected", "start": "running", "done": "done"}[state],
        )

    args = p.parse_args(argv)
    root = Path(args.root)
    return args.func(args, root)


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 4: Make queue script importable as `cipher_plan.scripts.queue`**

```bash
touch cipher_plan/scripts/__init__.py
```

- [ ] **Step 5: Run all tests**

```bash
uv run pytest cipher_plan/tests/ -v
```

Expected: all tests pass.

- [ ] **Step 6: Verify CLI works end-to-end with the template**

```bash
uv run python cipher_plan/scripts/queue.py list
```

Expected: each state listed; `pending` contains `JOB-TEMPLATE.md`.

- [ ] **Step 7: Commit**

```bash
git add cipher_plan/scripts/queue.py cipher_plan/scripts/__init__.py cipher_plan/tests/test_queue.py
git commit -m "cipher: queue CLI with TDD (list/show/approve/reject/start/done)"
```

---

### Task 7: 4B inference wrapper

Build the vLLM-based inference wrapper that mirrors Kaggle's inference parameters (temp=0.0, top_p=1.0, max_tokens=7680). Takes (model_path, adapter_path or None, prompts) and returns (id, prediction) tuples. Default runs against `cipher_plan/eval/held_out_real.csv` and writes a JSON to `cipher_plan/eval/results/`.

**Files:**
- Create: `cipher_plan/inference/__init__.py`
- Create: `cipher_plan/inference/run_inference.py`

- [ ] **Step 1: Implement the inference wrapper**

```python
# cipher_plan/inference/run_inference.py
"""vLLM-based cipher inference, mirroring Kaggle inference parameters.

Loads a base model (and optionally a LoRA adapter) and runs greedy generation
on a CSV of (id, prompt, [answer]) rows. Writes a JSON result file:
  {
    "model": "...",
    "adapter": "..." | null,
    "eval_set": "...",
    "predictions": [{"id":..., "prediction":..., "answer":...}, ...],
    "score": {...}  # if --score
  }
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from cipher_plan.eval.score import score_predictions  # noqa: E402

csv.field_size_limit(sys.maxsize)


KAGGLE_PARAMS = {
    "temperature": 0.0,
    "top_p": 1.0,
    "max_tokens": 7680,
    "max_model_len": 8192,
}


def load_eval_set(path: Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


def run(
    *,
    model_path: str,
    adapter_path: str | None,
    eval_set: Path,
    output: Path,
    gpu_id: int,
    score: bool,
) -> None:
    # Lazy import vLLM so unit tests / dry-runs without GPU don't fail
    import os

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(gpu_id))
    from vllm import LLM, SamplingParams  # noqa: PLC0415

    lora_request = None
    if adapter_path is not None:
        from vllm.lora.request import LoRARequest  # noqa: PLC0415

        lora_request = LoRARequest("cipher_adapter", 1, adapter_path)

    llm = LLM(
        model=model_path,
        enable_lora=adapter_path is not None,
        max_lora_rank=32,
        max_model_len=KAGGLE_PARAMS["max_model_len"],
        dtype="bfloat16",
        gpu_memory_utilization=0.85,
        tensor_parallel_size=1,
    )

    sp = SamplingParams(
        temperature=KAGGLE_PARAMS["temperature"],
        top_p=KAGGLE_PARAMS["top_p"],
        max_tokens=KAGGLE_PARAMS["max_tokens"],
    )

    rows = load_eval_set(eval_set)
    prompts = [r["prompt"] for r in rows]

    outputs = llm.generate(
        prompts,
        sp,
        lora_request=lora_request,
    )
    predictions = []
    for row, out in zip(rows, outputs):
        text = out.outputs[0].text if out.outputs else ""
        predictions.append({"id": row["id"], "prediction": text, "answer": row.get("answer", "")})

    result: dict = {
        "model": model_path,
        "adapter": adapter_path,
        "eval_set": str(eval_set),
        "predictions": predictions,
    }
    if score and all(r.get("answer") for r in rows):
        result["score"] = score_predictions(predictions)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as f:
        json.dump(result, f, indent=2)
    print(f"Wrote {len(predictions)} predictions to {output}")
    if "score" in result:
        s = result["score"]
        print(f"Accuracy: {s['accuracy']:.4f}  Wilson lower: {s['wilson_lower']:.4f}  ({s['n_correct']}/{s['n']})")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="HF path or local dir to base model")
    p.add_argument("--adapter", default=None, help="LoRA adapter dir (optional)")
    p.add_argument("--eval-set", default=str(REPO / "cipher_plan" / "eval" / "held_out_real.csv"))
    p.add_argument("--output", required=True)
    p.add_argument("--gpu-id", type=int, default=0)
    p.add_argument("--no-score", action="store_true", help="Skip scoring (no answer column)")
    args = p.parse_args(argv)
    run(
        model_path=args.model,
        adapter_path=args.adapter,
        eval_set=Path(args.eval_set),
        output=Path(args.output),
        gpu_id=args.gpu_id,
        score=not args.no_score,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 2: Create the inference package `__init__.py`**

```bash
touch cipher_plan/inference/__init__.py
```

- [ ] **Step 3: Verify the script parses args without launching vLLM**

```bash
uv run python cipher_plan/inference/run_inference.py --help
```

Expected: argparse help text appears.

- [ ] **Step 4: Commit**

```bash
git add cipher_plan/inference/ cipher_plan/inference/run_inference.py
git commit -m "cipher: 4B/30B vLLM inference wrapper (Kaggle-equivalent params)"
```

---

### Task 8: Axis 0 sub-task — Kaggle inference protocol probe

Inspect `nemotron-inference.ipynb` (the Kaggle inference notebook in the repo root) to determine:

1. Whether a system prompt is prepended.
2. The exact chat-template or prompt-template used.
3. Sampling parameters confirmed against the spec.
4. How `\boxed{}` extraction is implemented on the scoring side (if observable).

**Files:**
- Create: `cipher_plan/axes/00_baseline/kaggle_inference_protocol.md`

- [ ] **Step 1: Spawn a sub-agent to inspect the notebook and write the protocol doc**

Use the Agent tool with `subagent_type=Explore` and this prompt:

> "Read `/Users/kd/Desktop/proj/kaggle/nemotron/nemotron-inference.ipynb` (Jupyter notebook, ~85KB). Extract: (1) does the inference code prepend a system prompt or chat-template wrapper to each test row's prompt before sending to vLLM? (2) the exact prompt template applied — paste the relevant code. (3) all vLLM SamplingParams set (temperature, top_p, max_tokens, etc.). (4) how is `\boxed{}` extracted from generations on the scoring side, if visible in the notebook. (5) Any LoRA-loading details (adapter path, max_lora_rank). Write findings to `/Users/kd/Desktop/proj/kaggle/nemotron/cipher_plan/axes/00_baseline/kaggle_inference_protocol.md` as a structured markdown doc with section headers for each question, code blocks for the quoted code, and a final 'Implications for cipher_plan' section noting any deviation from our spec's assumption that prompts are passed raw. Report a 1-paragraph summary back."

- [ ] **Step 2: Read the agent's protocol doc and update spec assumptions if needed**

Open `cipher_plan/axes/00_baseline/kaggle_inference_protocol.md`. If a system prompt or chat template is present, edit `cipher_plan/inference/run_inference.py` to apply the same wrapping before passing prompts to vLLM. Otherwise, leave as-is.

- [ ] **Step 3: Commit findings (and code change if any)**

```bash
git add cipher_plan/axes/00_baseline/kaggle_inference_protocol.md
# add run_inference.py only if edits were needed
git commit -m "cipher: Axis 0 — Kaggle inference protocol findings"
```

---

### Task 9: Axis 0 sub-task — 4B model availability + tokenizer probe

Confirm the 4B proxy model exists, download or identify path, and characterize how the tokenizer encodes cipher words (the question that decides Axis 2's relevance).

**Files:**
- Create: `cipher_plan/axes/00_baseline/model_choice.md`
- Create: `cipher_plan/axes/00_baseline/tokenizer_probe.md`

- [ ] **Step 1: Spawn a sub-agent to investigate model availability**

Use the Agent tool with `subagent_type=general-purpose`:

> "Investigate availability of NVIDIA Nemotron-3-Nano-4B (or the smallest available Nemotron-3-Nano variant) on Hugging Face. Try `nvidia/Nemotron-3-Nano-4B`, `nvidia/Nemotron-3-Nano-4B-Base`, `nvidia/Nemotron-3-Nano-4B-A0.6B`, or similar names. Use WebFetch on https://huggingface.co/nvidia. If no exact 4B variant exists, list the next-smallest Nemotron-3 variants (8B? 9B?) available. Report: (a) the exact HF model id we should use as proxy, (b) its tokenizer config (if discoverable from the model card), (c) whether the tokenizer is identical to Nemotron-3-Nano-30B-A3B-BF16. If the only available proxy is ≥ 8B, note that and recommend whether the proxy strategy still makes sense. Write findings to `/Users/kd/Desktop/proj/kaggle/nemotron/cipher_plan/axes/00_baseline/model_choice.md`. Report a 1-paragraph summary."

- [ ] **Step 2: Spawn a sub-agent to probe the Nemotron tokenizer behavior on cipher inputs**

Use the Agent tool with `subagent_type=general-purpose`:

> "Write a small Python script and run it to probe how the Nemotron-3-Nano-30B-A3B-BF16 tokenizer encodes cipher prompts. The tokenizer is in the model directory on the home server (192.168.1.65) — use the existing tokenizer files locally if cached under `~/.cache/huggingface/`, else load from HF id `nvidia/Nemotron-3-Nano-30B-A3B-BF16`. Take 10 sample cipher prompts from `cipher_plan/eval/held_out_real.csv` (use pandas), tokenize each, and for each prompt report: (i) total token count, (ii) the tokenization of the QUERY ciphertext (the part after 'Now, decrypt the following text:') as a list of token strings, (iii) the tokenization of each demo ciphertext, (iv) histogram across 10 samples of avg tokens-per-ciphertext-word. Also compare against the space-separated version of each ciphertext (insert spaces between every char). Write a markdown report to `/Users/kd/Desktop/proj/kaggle/nemotron/cipher_plan/axes/00_baseline/tokenizer_probe.md` with a 'Recommendation for Axis 2' section that judges whether multi-character merges are significant (a merge that fuses ≥ 3 cipher chars into 1 token is significant). Report a 1-paragraph summary. If tokenizer not available locally, write a clear note in the file and stop."

- [ ] **Step 3: Read both reports and update plan assumptions if needed**

Open both files. If the 4B model isn't available, document the chosen alternative in `cipher_plan/README.md` and update the spec accordingly. If tokenization isn't a major problem (no merges of length ≥ 3 are common), de-prioritize Axis 2 in the next plan.

- [ ] **Step 4: Commit**

```bash
git add cipher_plan/axes/00_baseline/model_choice.md cipher_plan/axes/00_baseline/tokenizer_probe.md
git commit -m "cipher: Axis 0 — 4B model availability + tokenizer probe"
```

---

### Task 10: Axis 0 sub-task — GRPO/TRL compatibility with Nemotron-H

Determine if TRL's `GRPOTrainer` works on Nemotron-H (the hybrid Mamba + transformer architecture used by Nemotron-3-Nano). If not, note the fallback (verl, or custom rollout loop).

**Files:**
- Create: `cipher_plan/axes/00_baseline/grpo_compat.md`

- [ ] **Step 1: Spawn a sub-agent to investigate**

Use the Agent tool with `subagent_type=general-purpose`:

> "Investigate compatibility of TRL's GRPOTrainer with Nemotron-H (hybrid Mamba+transformer) and Nemotron-3-Nano-30B-A3B-BF16 specifically. Steps: (1) WebFetch the TRL docs page on GRPOTrainer (huggingface.co/docs/trl/main/en/grpo_trainer). (2) Check the TRL GitHub repo for any Nemotron or Mamba-related issues / PRs. (3) WebFetch the Nemotron-3-Nano-30B-A3B-BF16 model card on HF. (4) Look at the existing repo code: `scripts/nemotron_sft_zero3.py`, `scripts/nemotron_sft_notebook_multigpu.py` to identify any Nemotron-specific monkey-patches needed for HF Trainer. (5) Consider whether the alternative `verl` (ByteDance) is more compatible. Write a markdown report to `/Users/kd/Desktop/proj/kaggle/nemotron/cipher_plan/axes/00_baseline/grpo_compat.md` with sections: 'Likelihood TRL GRPO works out-of-the-box' (high/med/low), 'Known gotchas with Nemotron-H + HF training', 'Recommended fallback if TRL fails', 'Estimated effort to bring up GRPO on this stack' (in person-days). Report a 1-paragraph summary."

- [ ] **Step 2: Commit**

```bash
git add cipher_plan/axes/00_baseline/grpo_compat.md
git commit -m "cipher: Axis 0 — GRPO compatibility assessment"
```

---

### Task 11: First job manifest — 4B baseline inference

Write the first GPU job manifest for the 4B baseline. This is the model + held-out eval set we'll measure every variant against.

**Files:**
- Create: `cipher_plan/queue/pending/JOB-001.md`

- [ ] **Step 1: Write JOB-001 manifest**

The exact `model` field depends on Task 9's output. Use the placeholder `MODEL_ID_FROM_TASK_9` and fill in after Task 9 completes.

```yaml
---
id: JOB-001
axis: 00_baseline
variant: baseline_4b_held_out
hypothesis: "Establishes the 4B baseline accuracy on held_out_real.csv. Every subsequent 4B variant is compared to this number."
model: MODEL_ID_FROM_TASK_9
gpus: 1                              # one 5090, e.g., "5090:0"
estimated_wall: 30m
training_command: |
  (no training)
eval_command: |
  uv run python cipher_plan/inference/run_inference.py \
    --model MODEL_ID_FROM_TASK_9 \
    --eval-set cipher_plan/eval/held_out_real.csv \
    --output cipher_plan/eval/results/baseline_4b_held_out.json \
    --gpu-id 0
success_criterion: "JSON written; accuracy + Wilson CI reported; result becomes the 4B baseline anchor."
rollback: "rm cipher_plan/eval/results/baseline_4b_held_out.json"
---

# Notes

- This is purely measurement — no LoRA, no training.
- Re-running is byte-identical at temp=0.0; if it isn't, document why in tokenizer_probe.md.
- A second run on `synthetic_eval.csv` follows in JOB-001b once this completes.
```

- [ ] **Step 2: Summarize the manifest in chat and wait for approval**

Print to the user: "JOB-001 pending — 4B baseline on held_out_real (~30 min, 1 GPU). Approve?"

Wait for `approve JOB-001`.

- [ ] **Step 3: On approval, move and launch**

```bash
uv run python cipher_plan/scripts/queue.py approve JOB-001
# Then launch in a tmux pane (see tmux skill); kick off the eval_command from the manifest
```

- [ ] **Step 4: On completion, capture result and move to done/**

```bash
uv run python cipher_plan/scripts/queue.py done JOB-001 \
  --result "accuracy=<x>, wilson_lower=<y>, file=cipher_plan/eval/results/baseline_4b_held_out.json"
```

- [ ] **Step 5: Run the same JOB on synthetic_eval (JOB-001b) — write manifest, request approval, launch, record result**

Identical structure to JOB-001 but `--eval-set cipher_plan/eval/synthetic_eval.csv` and `--output baseline_4b_synthetic.json`.

- [ ] **Step 6: Commit the JOB manifests and the result JSONs**

```bash
git add cipher_plan/queue/done/JOB-001.md cipher_plan/queue/done/JOB-001b.md cipher_plan/eval/results/baseline_4b_*.json
git commit -m "cipher: Axis 0 — 4B baseline (held_out + synthetic)"
```

---

### Task 12: ~~30B baseline inference~~ — DROPPED

**Strategic change** (2026-05-15): home rig is reserved for 4B experiments only. 30B runs happen on cloud as the final combined-recipe training, not as per-axis confirmation. No 30B home inference is needed.

JOB-002 was queued and rejected for this reason. The 30B anchor (if we want one for the report) will come from a Kaggle submission of the un-adapted base model — that's cheap and represents what users actually see.

The rest of this section is preserved below for historical reference but is not part of the active plan.

<details>
<summary>Original Task 12 spec (not active)</summary>

Same as Task 11 but uses the existing 6-GPU sequential pipeline (`nemotron_inference_home.py` already in the repo).

**Files:**
- Create: `cipher_plan/queue/pending/JOB-002.md`

- [ ] **Step 1: Write JOB-002 manifest**

```yaml
---
id: JOB-002
axis: 00_baseline
variant: baseline_30b_held_out
hypothesis: "Establishes the 30B baseline accuracy on held_out_real.csv. The actual submission anchor. Comparing this to 4B baseline tells us how much harder 30B is to move."
model: NVIDIA-Nemotron-3-Nano-30B-A3B-BF16
gpus: 6                              # full home rig (3x5090 + 3x4090, mixed-arch split)
estimated_wall: 90m
training_command: |
  (no training)
eval_command: |
  # Reuse existing mixed-arch sharded inference (see nemotron_inference_home.py header)
  export CUDA_DEVICE_ORDER=PCI_BUS_ID
  export NEMOTRON_PP=3
  CUDA_VISIBLE_DEVICES=0,1,4 uv run python cipher_plan/inference/run_inference.py \
    --model <30B path> --eval-set cipher_plan/eval/held_out_real.csv \
    --output cipher_plan/eval/results/baseline_30b_held_out_shard0.json --gpu-id -1 &
  CUDA_VISIBLE_DEVICES=2,3,5 uv run python cipher_plan/inference/run_inference.py \
    --model <30B path> --eval-set cipher_plan/eval/held_out_real.csv \
    --output cipher_plan/eval/results/baseline_30b_held_out_shard1.json --gpu-id -1 &
  wait
  # Then merge the two shards into a single JSON; rescore the merged predictions.
success_criterion: "JSON written; accuracy + Wilson CI reported; result becomes the 30B baseline anchor."
rollback: "rm cipher_plan/eval/results/baseline_30b_held_out*.json"
---

# Notes

- Mixed-arch split (4090s + 5090s in separate vLLM processes) per nemotron_inference_home.py.
- May need to adapt run_inference.py to support `tensor_parallel_size` > 1 — current default is 1.
- This is the canonical anchor for the entire initiative.
```

- [ ] **Step 2: Adjust `run_inference.py` if needed to support tensor_parallel_size**

If the existing wrapper doesn't accept a `--tensor-parallel-size` flag, add one (default 1) that passes through to `vllm.LLM(...)`.

- [ ] **Step 3: Summarize, await approval, launch, record result**

Same flow as JOB-001. The 30B run takes longer; monitor via tmux.

- [ ] **Step 4: Commit**

```bash
git add cipher_plan/queue/done/JOB-002.md cipher_plan/eval/results/baseline_30b_held_out.json
git commit -m "cipher: Axis 0 — 30B baseline on held_out_real"
```

</details>

---

### Task 13: Failure taxonomy from baseline failures

Classify 100 failures from the 4B baseline (or 30B if 4B has too few correct) into the 6-category taxonomy. This output drives every subsequent axis's variant choices.

**Files:**
- Create: `cipher_plan/scripts/classify_failures.py`
- Create: `cipher_plan/axes/00_baseline/failure_taxonomy.md`

- [ ] **Step 1: Write a failure-classification helper script**

```python
# cipher_plan/scripts/classify_failures.py
"""Classify cipher failures into 6 categories using deterministic checks.

Categories:
  a — wrong letter mapping (consistent but wrong σ inferred)
  b — inconsistent mapping within one query (letter mapped to different chars in different positions)
  c — skipped or duplicated letter (length mismatch or extra/missing letter)
  d — output format wrong (no \boxed{} or extracted text empty)
  e — ran out of tokens (truncated generation)
  f — other

Heuristics:
  - format: extracted == "" or None  ⇒ d
  - generation ends without EOS / truncated near max_tokens ⇒ e
  - length mismatch (extracted.split() vs answer.split()) ⇒ c
  - same plaintext letter appears at different cipher positions but generation maps them to different decoded chars ⇒ b
  - otherwise ⇒ a
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from cipher_plan.eval.score import extract_boxed  # noqa: E402


def classify(prediction: str, answer: str, *, prompt: str | None = None) -> str:
    extracted = extract_boxed(prediction)
    if extracted is None or extracted == "":
        return "d"
    if len(prediction) >= 7500:  # near max_tokens=7680
        return "e"
    # length-of-words mismatch suggests skipped/duplicated letter or word
    if len(extracted.split()) != len(answer.split()):
        return "c"
    # Inconsistent mapping check: see if the implied σ⁻¹ is a function
    if prompt is not None:
        q_match = re.search(r"Now, decrypt the following text:\s*(.*)$", prompt, re.IGNORECASE)
        if q_match:
            ciphertext = q_match.group(1).strip()
            cipher_chars = "".join(ciphertext.split())
            plain_chars = "".join(extracted.split())
            if len(cipher_chars) == len(plain_chars):
                mapping: dict[str, str] = {}
                inconsistent = False
                for c, p in zip(cipher_chars, plain_chars):
                    if c in mapping and mapping[c] != p:
                        inconsistent = True
                        break
                    mapping[c] = p
                if inconsistent:
                    return "b"
    return "a"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--predictions", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--n", type=int, default=100)
    args = p.parse_args()
    with open(args.predictions) as f:
        data = json.load(f)
    preds = data["predictions"]
    # Filter to failures
    failures = [r for r in preds if (extract_boxed(r["prediction"]) or "").strip() != r["answer"].strip()]
    sample = failures[: args.n]
    counts: Counter[str] = Counter()
    rows = []
    for r in sample:
        c = classify(r["prediction"], r["answer"])
        counts[c] += 1
        rows.append({"id": r["id"], "answer": r["answer"], "extracted": extract_boxed(r["prediction"]), "category": c})
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Cipher failure taxonomy",
        "",
        f"Source: {args.predictions}",
        f"Failures examined: {len(sample)} of {len(failures)} total failures",
        "",
        "## Category counts",
        "",
        "| Category | Count | Pct |",
        "|---|---|---|",
    ]
    for cat, n in counts.most_common():
        pct = 100 * n / max(1, len(sample))
        lines.append(f"| {cat} | {n} | {pct:.1f}% |")
    lines += [
        "",
        "## Sample failures (first 20)",
        "",
        "| id | category | extracted | answer |",
        "|---|---|---|---|",
    ]
    for r in rows[:20]:
        ext = (r["extracted"] or "")[:60]
        ans = r["answer"][:60]
        lines.append(f"| {r['id']} | {r['category']} | {ext} | {ans} |")
    lines += [
        "",
        "## Legend",
        "",
        "- a: wrong mapping (consistent but wrong σ)",
        "- b: inconsistent mapping within one query",
        "- c: skipped/duplicated letter (length mismatch)",
        "- d: output format wrong (no \\boxed{})",
        "- e: ran out of tokens",
        "- f: other",
    ]
    out_path.write_text("\n".join(lines))
    print(f"Wrote taxonomy to {out_path}")
    print(f"Distribution: {dict(counts)}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run the classifier on the 4B baseline output**

```bash
uv run python cipher_plan/scripts/classify_failures.py \
  --predictions cipher_plan/eval/results/baseline_4b_held_out.json \
  --output cipher_plan/axes/00_baseline/failure_taxonomy_4b.md \
  --n 100
```

Expected: prints distribution counts; file written with table.

- [ ] **Step 3: ~~Run the classifier on the 30B baseline output~~ — DROPPED with Task 12.**

- [ ] **Step 4: Manually review 20 failures and refine taxonomy**

Open each `failure_taxonomy_*.md` and the corresponding `_results/baseline_*.json`. For 20 failures, read the full `prediction` and check if the auto-classification is correct. If a category is wildly off, edit the classifier heuristics in `classify_failures.py` and re-run.

Write any manual observations to `cipher_plan/axes/00_baseline/failure_taxonomy.md` as a synthesis:
- Which categories dominate the 4B failures? The 30B failures?
- Is there a category whose share would shrink most from a specific axis (e.g., category d → format reward in Axis 5; category c → tokenization fix in Axis 2)?
- Any unexpected pattern?

- [ ] **Step 5: Commit**

```bash
git add cipher_plan/scripts/classify_failures.py cipher_plan/axes/00_baseline/failure_taxonomy_*.md cipher_plan/axes/00_baseline/failure_taxonomy.md
git commit -m "cipher: Axis 0 — failure taxonomy on 4B and 30B baselines"
```

---

### Task 14: Initiative tracker update + next-plan handoff

Update the README to reflect Axis 0 completion, set up the handoff to per-axis plans.

**Files:**
- Modify: `cipher_plan/README.md`
- Create: `docs/superpowers/plans/next-steps.md` (a short index pointing at per-axis plans to be written)

- [ ] **Step 1: Update `cipher_plan/README.md` state table**

Set Axis 0 status to `done` with a link to its final artifacts (`failure_taxonomy.md`, baselines, model_choice). Set every other axis to `ready (plan pending)`.

Also fill in the 4B baseline number and 30B baseline number in a new "Baseline anchors" section.

- [ ] **Step 2: Create `docs/superpowers/plans/next-steps.md`**

A small index file noting which per-axis plans to write next, in what order:

```markdown
# Cipher initiative — per-axis plans

Axis 0 (foundation + baseline) is done. The plans below are written individually after Axis 0 finalizes; each is informed by the failure taxonomy.

Order of writing:
1. Axis 1 plan (CoT structure) — fastest path to gain, no novel infra needed.
2. Axis 2 plan (tokenization handling) — only if tokenizer_probe says merges matter.
3. Axis 3 plan (synthetic data generator extensions) — extends what we already have.
4. Axis 6 plan (internal verification CoT) — small, parallel to Axis 1.
5. Axis 7 plan (distill teacher) — API budget approval needed.
6. Axis 4 plan (SFT mode) — combines 1+2+3+7 winners.
7. Axis 5 plan (RL GRPO) — requires Axis 4 winner and GRPO compatibility (Task 10 output).
8. Combination phase plan — after enough axis winners exist.
```

- [ ] **Step 3: Commit**

```bash
git add cipher_plan/README.md docs/superpowers/plans/next-steps.md
git commit -m "cipher: Axis 0 complete — handoff to per-axis plans"
```

---

## Self-Review

Spec coverage check:

- Repo layout: ✅ Tasks 1–14 build the structure in spec §"Repo layout".
- Queue protocol: ✅ Task 6 builds the CLI; Tasks 11/12 exercise pending→approved→done flow.
- Eval harness: ✅ Tasks 3–5 build the scorer, real held-out, synthetic eval.
- Statistical bar (Wilson CI): ✅ Task 3 step 7 implements `wilson_ci_lower`.
- No-leakage discipline: ✅ Task 3 step 7 enforces it via assertion in `score_predictions`.
- Axis 0 sub-tasks: ✅ Tasks 8 (Kaggle protocol), 9 (4B availability + tokenizer probe), 10 (GRPO compat).
- Baseline runs: ✅ Tasks 11–12 (4B and 30B).
- Failure taxonomy: ✅ Task 13.
- Per-axis plans deferred: ✅ Task 14 sets up the handoff.

Placeholder scan:
- "MODEL_ID_FROM_TASK_9" in Task 11: explicit dependency on Task 9 output; resolved before JOB-001 is launched.
- No "TBD" / "TODO" / "fill in" anywhere else.

Type consistency:
- `extract_boxed` signature: `(text: str | None) -> str | None`. Used in Task 3 tests, Task 13 classifier — consistent.
- `score_predictions` signature: `(predictions, training_ids=None)`. Used in Task 3 test + Task 7 inference wrapper — consistent.
- `is_held_out` / `partition_ids` from `eval/split.py`: used by Task 4 script — consistent.
- `generate_problem` kwargs: `seed, n_demos, query_words, vocab` — used by Tasks 2 (tests) and 5 (eval builder) — consistent.

No gaps found.
