"""Build the SFT dataset for the cryptarithm 4B LoRA pilot.

Source: huikang's 1555 hand-crafted reasoning traces at
`dataset/huikang-upstream/reasoning/<id>.txt` — one per cryptarithm
puzzle in train.csv. His concat-default heuristic produces the gold
answer for 39.5% of cryptarithm puzzles (76% on Template A ≤3 symbols,
7% on Template B ≥7 symbols).

We keep only the verified-correct traces (the ones whose final
\\boxed{} matches the gold answer) and restrict to ids in the `train`
split — never holdout_val/test/guess. Net SFT corpus is ~428 puzzles:
  ~389 Template A
  ~ 39 Template B (precious — the few hard-puzzle solves we have)

Output JSONL shape, one row per puzzle:
  {
    "id": ...,
    "messages": [
      {"role": "user",      "content": "<original prompt + boxed-suffix>"},
      {"role": "assistant", "content": "<huikang trace>"},
    ],
    "rule_signature": ..., "subtype": ..., "n_distinct_symbols": ...,
    "bucket": "template_a_low" | "template_b_high",
    "trace_words": int,
  }

Why this exact format:
  * Two-message conversation matches what TRL's SFTTrainer expects.
  * `apply_chat_template(...)` will wrap user and assistant turns
    correctly for Nemotron-H.
  * The boxed-suffix is appended at dataset-build time so that train
    prompts match eval prompts exactly (a known SFT-regression pitfall
    documented in the bit_manipulation_plan post-mortem).
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import pandas as pd

from .grader import extract_answer, verify


_BOXED_SUFFIX = (
    "\n\nPlease put your final answer inside `\\boxed{}`. "
    "For example: `\\boxed{your answer}`"
)


def _bucket(n_distinct_symbols: int) -> str:
    if n_distinct_symbols <= 3:
        return "template_a_low"
    if n_distinct_symbols <= 6:
        return "mid"
    return "template_b_high"


def build(
    classified_parquet: Path,
    splits_json: Path,
    trace_dir: Path,
    out_path: Path,
    splits_to_include: tuple[str, ...] = ("train",),
    verify_against_gold: bool = True,
) -> dict:
    """Build the SFT JSONL.

    Args:
        classified_parquet: dataset/.../crypta_train_classified.parquet
        splits_json: dataset/.../crypta_splits.json — id-lists per split
        trace_dir: directory of huikang's <id>.txt traces
        out_path: where to write the SFT JSONL
        splits_to_include: which splits to draw from. Default ("train",)
            to avoid leakage into val/test.
        verify_against_gold: if True (default), only emit rows whose
            trace's final \\boxed answer matches the puzzle's gold.

    Returns:
        Aggregate stats dict.
    """
    df = pd.read_parquet(classified_parquet)
    splits = json.loads(splits_json.read_text())
    eligible: set[str] = set()
    for name in splits_to_include:
        eligible |= set(splits[name])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_total = n_eligible = n_no_trace = n_unverified = n_kept = 0
    by_bucket: dict[str, int] = {"template_a_low": 0, "mid": 0, "template_b_high": 0}

    with out_path.open("w") as fout:
        for _, row in df.iterrows():
            n_total += 1
            id_ = str(row["id"])
            if id_ not in eligible:
                continue
            n_eligible += 1
            trace_path = trace_dir / f"{id_}.txt"
            if not trace_path.exists():
                n_no_trace += 1
                continue
            trace = trace_path.read_text()
            if verify_against_gold:
                pred = extract_answer(trace)
                if not verify(str(row["answer"]), pred):
                    n_unverified += 1
                    continue
            bucket = _bucket(int(row["n_distinct_symbols"]))
            sft_row = {
                "id": id_,
                "messages": [
                    {"role": "user", "content": str(row["prompt"]) + _BOXED_SUFFIX},
                    {"role": "assistant", "content": trace.strip()},
                ],
                "rule_signature": str(row.get("rule_signature", "")),
                "subtype": str(row.get("subtype", "")),
                "n_distinct_symbols": int(row["n_distinct_symbols"]),
                "bucket": bucket,
                "gold": str(row["answer"]),
                "trace_words": len(trace.split()),
            }
            fout.write(json.dumps(sft_row, ensure_ascii=False) + "\n")
            n_kept += 1
            by_bucket[bucket] += 1

    return {
        "out_path": str(out_path),
        "n_total_classified": n_total,
        "n_eligible_split": n_eligible,
        "n_missing_trace": n_no_trace,
        "n_unverified_dropped": n_unverified,
        "n_kept": n_kept,
        "by_bucket": by_bucket,
        "splits_included": list(splits_to_include),
    }


def _cli() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--classified",
        type=Path,
        default=Path("cryptarithm_plan/data/crypta_train_classified.parquet"),
    )
    ap.add_argument(
        "--splits-json",
        type=Path,
        default=Path("cryptarithm_plan/data/crypta_splits.json"),
    )
    ap.add_argument(
        "--trace-dir",
        type=Path,
        default=Path("dataset/huikang-upstream/reasoning"),
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("cryptarithm_plan/data/sft/huikang_verified_train.jsonl"),
    )
    ap.add_argument(
        "--splits",
        nargs="+",
        default=["train"],
        help="Which splits to include (avoid val/test to prevent leakage)",
    )
    ap.add_argument("--no-verify", action="store_true", help="Skip gold verification (debug only)")
    args = ap.parse_args()

    stats = build(
        classified_parquet=args.classified,
        splits_json=args.splits_json,
        trace_dir=args.trace_dir,
        out_path=args.out,
        splits_to_include=tuple(args.splits),
        verify_against_gold=not args.no_verify,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    _cli()
