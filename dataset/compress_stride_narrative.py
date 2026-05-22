#!/usr/bin/env python3
"""
Strategy 1 + Strategy 3: compress verbose narrative from bit-manipulation reasoning traces.

Strategy 1 — stride/synthesis narrative:
  - Within each op-section's Left/Right blocks: drop verbose stride-description
    sentences ("Consecutive X stride of N...", "From bit B, only one bit fits...",
    "No left/right-anchored X stride...").  Keep "Left", "Right", "Best: ..." lines.
  - Replace the synthesis block ("Now I pick the best stride pattern..." through the
    duplicate "Matched" section) with just the "Anchors locked in: ..." line.
    The "Selected" section and "Applying to ..." that follow are untouched.

Strategy 3 — per-section explanatory boilerplate:
  - Remove the intro preamble ("Let me work out the rule...", "I will examine...",
    "Breaking down each output example bit by bit...", "Now the input side...").
  - Remove the column-format explanation ("Reading each output bit position as a
    column...", "In the tables below, each row shows:...").
  - Remove the "can already see constant output bits" observation line (the
    Constant section matrix captures the same information).
  - Remove per-section one-line explanations ("Can any output bit be AND(...)?...",
    "Can any output bit be the bitwise NOT...?", "Are any output bits constant...?").
  - Remove the application transition sentence ("Now I apply each rule to the
    question input...").

What is preserved (all reasoning steps):
  - All op-section column-matching matrices and "Matching output" summaries
  - All bit-expansion tables and output/input column summaries
  - Section headers (Identity, NOT, Constant, AND, OR, XOR, AND-NOT, OR-NOT, XOR-NOT)
  - Left/Right stride sub-headers and Best: lines
  - Anchors locked in: line
  - Selected / "The final rule for each output bit:" section
  - "Applying to ..." step-by-step input/output computation
  - \\boxed{answer}

Usage:
  uv run dataset/compress_stride_narrative.py
  uv run dataset/compress_stride_narrative.py --dry-run   # print stats only
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
SRC  = ROOT / "dataset" / "reasoning_bit_manipulation.jsonl"
DST  = ROOT / "dataset" / "reasoning_bit_manipulation_s1s3.jsonl"


# ── Strategy 1 patterns ──────────────────────────────────────────────────────

# Lines that START the synthesis block
_SYNTHESIS_START = re.compile(r"^Now I pick the best stride pattern", re.IGNORECASE)

# Lines that mark the "Selected" section (end of synthesis, keep from here on)
_SELECTED_START  = re.compile(r"^Selected$")

# Lines inside Left/Right blocks that are verbose stride narrative (to be dropped)
_STRIDE_NARRATIVE = re.compile(
    r"^("
    r"Consecutive\s"                           # "Consecutive X stride of N..."
    r"|From bit \d+,"                          # "From bit 7, only one bit fits..."
    r"|No left-anchored\s"                     # "No left-anchored X stride..."
    r"|No right-anchored\s"                    # "No right-anchored X stride..."
    r"|The stride would\s"                     # trailing explanation (rare standalone)
    r")"
)


# ── Strategy 3 patterns ──────────────────────────────────────────────────────

# Preamble / section-transition lines to drop
_S3_BOILERPLATE = re.compile(
    r"^("
    # Intro preamble
    r"Let me work out the rule\s"
    r"|I will examine each output bit"
    r"|Breaking down each output example bit by bit"
    r"|Now the input side,"
    # Column-format explanations
    r"|Reading each output bit position as a column"
    r"|In the tables below, each row shows:"
    # Constant-bit observation (Constant section matrix covers this)
    r"|I can already see constant output bits:"
    # Per-section one-liners
    r"|Can any output bit be a direct copy"
    r"|Can any output bit be the bitwise NOT"
    r"|Are any output bits constant"
    r"|Can any output bit be AND\(in\[a\], in\[b\]\)"
    r"|Can any output bit be OR\(in\[a\], in\[b\]\)"
    r"|Can any output bit be XOR\(in\[a\], in\[b\]\)"
    r"|Can any output bit be AND\(in\[a\], NOT"
    r"|Can any output bit be OR\(in\[a\], NOT"
    r"|Can any output bit be XOR\(in\[a\], NOT"
    # Application transition sentence
    r"|Now I apply each rule to the question input"
    r")"
)


def compress_trace(trace: str) -> str:
    lines = trace.split("\n")
    out: list[str] = []

    in_synthesis = False
    anchors_line: str | None = None  # "Anchors locked in: ..." line

    i = 0
    while i < len(lines):
        line = lines[i]

        # ── Synthesis block handling ──────────────────────────────────────────
        if _SYNTHESIS_START.match(line.strip()):
            in_synthesis = True
            anchors_line = None
            i += 1
            continue

        if in_synthesis:
            stripped = line.strip()
            # Capture the Anchors line for the compact replacement
            if stripped.startswith("Anchors locked in:"):
                anchors_line = stripped
            # Stop the synthesis block when we hit "Selected"
            if _SELECTED_START.match(stripped):
                in_synthesis = False
                # Emit the compact anchor summary then the Selected header
                if anchors_line:
                    out.append(anchors_line)
                    out.append("")
                out.append(line)  # "Selected"
                i += 1
                continue
            i += 1
            continue

        # ── Strategy 1: per-section Left/Right stride narrative ──────────────
        if _STRIDE_NARRATIVE.match(line.strip()):
            i += 1
            continue

        # ── Strategy 3: per-section explanatory boilerplate ──────────────────
        if _S3_BOILERPLATE.match(line.strip()):
            i += 1
            continue

        out.append(line)
        i += 1

    result = "\n".join(out).lstrip("\n")
    return "We need to deduce the transformation by matching the example outputs.\n\n" + result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true",
                        help="Print stats only; do not write output file.")
    args = parser.parse_args(argv)

    records = [json.loads(l) for l in SRC.read_text().splitlines() if l.strip()]
    print(f"Loaded {len(records)} records from {SRC.name}")

    orig_chars: list[int] = []
    comp_chars: list[int] = []
    results: list[dict] = []

    for rec in records:
        orig = rec.get("reasoning_trace", "")
        comp = compress_trace(orig)
        orig_chars.append(len(orig))
        comp_chars.append(len(comp))
        suffix = "\nPlease put your final answer inside `\\boxed{}`. For example: `\\boxed{your answer}`"
        prompt = rec.get("prompt", "")
        if not prompt.endswith(suffix):
            prompt = prompt + suffix
        results.append({**rec, "prompt": prompt, "reasoning_trace": comp})

    total_orig = sum(orig_chars)
    total_comp = sum(comp_chars)
    reduction  = 100 * (1 - total_comp / total_orig)

    print(f"\nChar stats (original → compressed):")
    print(f"  Mean  : {total_orig/len(orig_chars):>8.0f} → {total_comp/len(comp_chars):>8.0f}")
    print(f"  Max   : {max(orig_chars):>8,} → {max(comp_chars):>8,}")
    print(f"  Total : {total_orig:>10,} → {total_comp:>10,}")
    print(f"  Reduction: {reduction:.1f}%")

    if args.dry_run:
        print("\n--dry-run: no file written.")
        return

    with DST.open("w") as f:
        for rec in results:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"\nWrote {len(results)} records to {DST.name}")
    print(f"(previous s1-only file: reasoning_bit_manipulation_s1.jsonl)")


if __name__ == "__main__":
    main()
