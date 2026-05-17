#!/usr/bin/env python3
"""Generate CoT-annotated SFT datasets for axis-S CoT format ablation.

Reads data/synth_v1.jsonl and produces 5 JSONL files under data/:
  sft_S0_answer_only.jsonl   — (prompt, answer) only, no CoT
  sft_S1_default_cot.jsonl   — (prompt, default-style CoT)
  sft_S2_compact_cot.jsonl   — (prompt, compact CoT)
  sft_S3_verbose_cot.jsonl   — (prompt, verbose CoT)
  sft_S4_concat_aware.jsonl  — (prompt, concat-aware CoT)

Each output record:
  {
    "id": "<puzzle_id>",
    "prompt": "<original puzzle prompt>",
    "completion": "<CoT ending in \\boxed{answer}>"    (or just answer for S0),
    "answer": "<gold answer>",
    "style": "default" | ...
  }

Usage:
    uv run python cryptarithm_guess_plan/scripts/generate_sft_datasets.py \
        --input cryptarithm_guess_plan/data/synth_v1.jsonl \
        --out-dir cryptarithm_guess_plan/data \
        [--limit 10000]  # default: all puzzles
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# Allow running from project root
_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT.parent))

_PLAN_ROOT = Path(__file__).resolve().parent.parent
if str(_PLAN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLAN_ROOT))

from cryptag.teacher_cot import generate_teacher_cot  # noqa: E402


_STYLES = [
    ("S0", "answer_only",        None),
    ("S1", "default_cot",        "default"),
    ("S2", "compact_cot",        "compact"),
    ("S3", "verbose_cot",        "verbose"),
    ("S4", "concat_aware",       "concat_aware"),
    ("S5", "constraint_verify",  "constraint_verify"),
    ("S7", "constraint_derive",  "constraint_derive"),
]


def _make_completion(puzzle: dict, style: str | None) -> str:
    """Build the completion string for a given style."""
    if style is None:
        # S0: answer-only baseline
        return f"\\boxed{{{puzzle['answer']}}}"
    return generate_teacher_cot(puzzle, style=style)


def main():
    ap = argparse.ArgumentParser(description="Generate SFT CoT datasets")
    ap.add_argument(
        "--input",
        default="cryptarithm_guess_plan/data/synth_v1.jsonl",
        help="Input JSONL (synth_v1.jsonl)",
    )
    ap.add_argument(
        "--out-dir",
        default="cryptarithm_guess_plan/data",
        help="Output directory for SFT JSONL files",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of puzzles to process (default: all)",
    )
    ap.add_argument(
        "--styles",
        nargs="+",
        default=None,
        help="Subset of styles to generate (e.g. S0 S1). Default: all.",
    )
    args = ap.parse_args()

    in_path = Path(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not in_path.exists():
        print(f"ERROR: Input file not found: {in_path}", file=sys.stderr)
        sys.exit(1)

    # Filter styles if requested
    styles_to_run = _STYLES
    if args.styles:
        styles_to_run = [s for s in _STYLES if s[0] in args.styles]

    # Load puzzles
    print(f"Loading puzzles from {in_path} ...", flush=True)
    t0 = time.monotonic()
    puzzles = []
    with in_path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            puzzles.append(json.loads(line))
            if args.limit and len(puzzles) >= args.limit:
                break

    print(f"Loaded {len(puzzles)} puzzles in {time.monotonic() - t0:.1f}s", flush=True)

    for axis_id, name, style in styles_to_run:
        out_path = out_dir / f"sft_{axis_id}_{name}.jsonl"
        print(f"\nGenerating {out_path.name} (style={style!r}) ...", flush=True)
        t1 = time.monotonic()

        written = 0
        skipped = 0
        with out_path.open("w") as fout:
            for i, puzzle in enumerate(puzzles):
                if i % 1000 == 0 and i > 0:
                    elapsed = time.monotonic() - t1
                    rate = i / elapsed
                    print(
                        f"  {i}/{len(puzzles)} puzzles ({rate:.0f}/s, "
                        f"{written} written, {skipped} skipped)",
                        flush=True,
                    )

                try:
                    completion = _make_completion(puzzle, style)
                    record = {
                        "id": puzzle["id"],
                        "prompt": puzzle["prompt"],
                        "completion": completion,
                        "answer": puzzle["answer"],
                        "style": style if style else "answer_only",
                    }
                    fout.write(json.dumps(record) + "\n")
                    written += 1
                except (ValueError, KeyError) as e:
                    skipped += 1
                    if skipped <= 5:
                        print(f"  SKIP puzzle {puzzle.get('id','?')}: {e}", flush=True)

        elapsed = time.monotonic() - t1
        rate = written / elapsed if elapsed > 0 else 0
        print(
            f"  Done: {written} written, {skipped} skipped in {elapsed:.1f}s "
            f"({rate:.0f}/s) → {out_path}",
            flush=True,
        )

    print("\nAll datasets generated.", flush=True)


if __name__ == "__main__":
    main()
