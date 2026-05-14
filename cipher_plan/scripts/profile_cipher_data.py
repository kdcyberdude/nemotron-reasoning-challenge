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
