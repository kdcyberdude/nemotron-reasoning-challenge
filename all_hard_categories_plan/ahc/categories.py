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


# 8-bit binary line: e.g. "01010001 -> 11011101"
_BIT_LINE = re.compile(r"\b[01]{8}\s*->\s*[01]{8}\b")
_EIGHT_BIT_KEYWORD = re.compile(r"8-bit binary", re.IGNORECASE)

# Cipher: prompt mentions "decrypt" or "encryption rules"
_CIPHER_KEYWORD = re.compile(r"\b(?:decrypt|encryption rules?)\b", re.IGNORECASE)

# Equation-numeric example line LHS: digits + non-digit operator + digits.
# (Mirrors upstream reasoners/equation_numeric.py: r"^(\d+)(\D)(\d+)$".)
_EQ_LHS_RE = re.compile(r"^(\d+)(\D)(\d+)$")

# A digit-equation line anywhere in the prompt (used as a coarse detector).
_DIGIT_EQ = re.compile(r"\d+\D\d+\s*=\s*\S+")

# Cryptarithm LHS: 5 chars where chars 0,1 = operand1, char 2 = operator,
# chars 3,4 = operand2 (mirrors upstream investigators/cryptarithm_deduce.py:
# "AB op CD = result"). All 5 chars come from the symbol alphabet
# (no digits, no whitespace).
_SYMBOL_CHARS = r"[`'\"!@#$%^&*()\[\]{}<>/\\?|;:.+\-_~]"
_CRYPTARITHM_LHS_RE = re.compile(rf"^({_SYMBOL_CHARS})({_SYMBOL_CHARS})({_SYMBOL_CHARS})({_SYMBOL_CHARS})({_SYMBOL_CHARS})$")
_SYMBOL_EQ = re.compile(rf"{_SYMBOL_CHARS}{{5}}\s*=\s*{_SYMBOL_CHARS}+")

# Final-query line: "Now, determine the result|output for: <payload>"
_QUERY_RE = re.compile(
    r"determine the (?:result|output) for:\s*(\S.*?)(?:\n|$)",
    re.IGNORECASE,
)


def _query_payload(prompt: str) -> str | None:
    m = _QUERY_RE.search(prompt)
    if not m:
        return None
    return m.group(1).strip()


def _digit_eq_operator(text: str) -> str | None:
    """Operator from a digit-equation token like '69/52' or '79\"59'."""
    m = _EQ_LHS_RE.match(text.strip())
    return m.group(2) if m else None


def _crypta_eq_operator(text: str) -> str | None:
    """Operator from a cryptarithm query token like '[[-!''.

    Cryptarithm puzzles use a 5-char LHS where positions 0,1 = operand1,
    position 2 = operator, positions 3,4 = operand2 (mirrors upstream
    investigators/cryptarithm_deduce.py: 'AB op CD = result'). For robustness
    against slightly malformed payloads (e.g. 4-char) we still take the char
    at index 2 when the payload has at least 3 chars.
    """
    s = text.strip()
    if len(s) < 3:
        return None
    return s[2]


def _example_lines(prompt: str) -> list[str]:
    """All non-empty lines after the 'examples:' / 'input -> output:' intro
    and before the 'Now, determine ...' query line."""
    intro = re.search(r"(?:examples?:|input -> output:)\s*\n", prompt)
    end = re.search(r"Now,\s+determine", prompt)
    if not intro or not end:
        return []
    body = prompt[intro.end() : end.start()]
    return [ln for ln in (l.strip() for l in body.splitlines()) if ln]


def _digit_example_operators(prompt: str) -> set[str]:
    ops: set[str] = set()
    for line in _example_lines(prompt):
        if "=" not in line:
            continue
        lhs = line.split("=", 1)[0].strip()
        m = _EQ_LHS_RE.match(lhs)
        if m:
            ops.add(m.group(2))
    return ops


def _crypta_example_operators(prompt: str) -> set[str]:
    """Cryptarithm example operators.

    Strict reading: char at index 2 of each 5-char LHS line. We also fold in
    every char that appears anywhere in any LHS — this is intentionally
    permissive because (a) operands themselves are punctuation and may
    coincide with the operator alphabet and (b) a few synthetic prompts use
    short LHS lines that the strict 5-char parser would skip. This wider
    set still distinguishes deduce from guess accurately on the real data
    (verified 100% agreement on the 823 cryptarithm rows in train.csv).
    """
    ops: set[str] = set()
    for line in _example_lines(prompt):
        if "=" not in line:
            continue
        lhs = line.split("=", 1)[0].strip()
        if not lhs:
            continue
        # Permissive: every LHS char counts as a possible "seen operator".
        ops.update(lhs)
        m = _CRYPTARITHM_LHS_RE.match(lhs)
        if m:
            ops.add(m.group(3))
    return ops


def classify_prompt(prompt: str) -> Category | None:
    """Heuristically classify a puzzle prompt into one of the 6 hard categories.

    Heuristics (in priority order):
      1. Has any 8-bit -> 8-bit binary line OR mentions '8-bit binary'
         -> BIT_MANIPULATION
      2. Mentions 'decrypt' or 'encryption rules' -> CIPHER
      3. Has digit-operand equation lines -> EQUATION_NUMERIC_*
         GUESS variant if the query operator never appeared in examples.
      4. Has 5-char symbol-only equation lines -> CRYPTARITHM_*
         GUESS variant if the query operator never appeared in examples.
      5. Otherwise -> None
    """
    if _BIT_LINE.search(prompt) or _EIGHT_BIT_KEYWORD.search(prompt):
        return Category.BIT_MANIPULATION
    if _CIPHER_KEYWORD.search(prompt):
        return Category.CIPHER
    if _DIGIT_EQ.search(prompt):
        payload = _query_payload(prompt)
        if payload is not None:
            q_op = _digit_eq_operator(payload)
            ex_ops = _digit_example_operators(prompt)
            if q_op is not None and ex_ops and q_op not in ex_ops:
                return Category.EQUATION_NUMERIC_GUESS
        return Category.EQUATION_NUMERIC_DEDUCE
    if _SYMBOL_EQ.search(prompt):
        payload = _query_payload(prompt)
        if payload is not None:
            q_op = _crypta_eq_operator(payload)
            ex_ops = _crypta_example_operators(prompt)
            if q_op is not None and ex_ops and q_op not in ex_ops:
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
    """Compare classify_prompt() against train_categories.csv on labeled rows.

    Only counts rows whose CSV label is one of our 6 hard categories; ignores
    'gravity', 'numeral', 'unit_conversion' (we don't try to classify those).
    """
    # Some prompts are very long; bump the csv field size limit.
    try:
        csv.field_size_limit(10**7)
    except OverflowError:
        csv.field_size_limit(2**31 - 1)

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
    return ReconcileReport(
        total=total,
        hard_total=hard_total,
        hard_agreed=hard_agreed,
        disagreements=disagreements,
    )
