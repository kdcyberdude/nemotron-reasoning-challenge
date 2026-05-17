"""Transform held_out_real.csv prompts to character-separated cipher format.

Substitution ciphers operate at character level, but current tokenization merges
cipher words like "fnaogwb" into sub-tokens, obscuring individual letter mappings.

Transform: add spaces between every letter in cipher-side tokens only.
- Demo lines: "fnaogwb -> watches" → "f n a o g w b -> watches"
- Query line: "Now, decrypt the following text: fnaogwb mws"
              → "Now, decrypt the following text: f n a o g w b m w s"

Plaintext side (right of ->) is kept as-is (word level) so \boxed{} answers
remain in word format and score correctly against the original answer strings.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

QUERY_PREFIX = "Now, decrypt the following text: "


def spaceout_word(word: str) -> str:
    return " ".join(word)


def transform_demo_line(line: str) -> str:
    if " -> " not in line:
        return line
    cipher_part, plain_part = line.split(" -> ", 1)
    # Space out each cipher word; preserve space between cipher words as double-space
    cipher_sp = "  ".join(spaceout_word(w) for w in cipher_part.split())
    return f"{cipher_sp} -> {plain_part}"


def transform_query_line(line: str) -> str:
    if not line.startswith(QUERY_PREFIX):
        return line
    cipher_text = line[len(QUERY_PREFIX):]
    cipher_sp = "  ".join(spaceout_word(w) for w in cipher_text.split())
    return f"{QUERY_PREFIX}{cipher_sp}"


def transform_prompt(prompt: str) -> str:
    lines = prompt.split("\n")
    out = []
    for line in lines:
        if " -> " in line:
            out.append(transform_demo_line(line))
        elif line.startswith(QUERY_PREFIX):
            out.append(transform_query_line(line))
        else:
            out.append(line)
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-csv", type=Path,
                    default=REPO / "cipher_plan/eval/held_out_real.csv")
    ap.add_argument("--out-csv", type=Path,
                    default=REPO / "cipher_plan/eval/held_out_real_charsp.csv")
    args = ap.parse_args()

    rows = []
    with args.in_csv.open(newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        for row in reader:
            row["prompt"] = transform_prompt(row["prompt"])
            rows.append(row)

    with args.out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {args.out_csv}")
    # Show sample
    sample = rows[0]
    print(f"\nSample prompt (first 600 chars):")
    print(sample["prompt"][:600])


if __name__ == "__main__":
    main()
