"""Tokenize a training corpus and report length percentiles per category.

Encodes the EXACT format that train_sft.py uses: chat template with
enable_thinking=True + add_generation_prompt=True, BOXED_SUFFIX appended to
user content, completion either column-driven or `\\boxed{answer}` fallback.

Use this to pick max_seq before SFT — per `feedback_sft_max_seq_p99` memory:
default max_seq=4096 silently truncates labels and produces zero adapter lift
(cryptarithm EXP-S01 trap, 91% truncation rate, healthy trainable% but no
generation-behaviour change).

Usage:
  uv run python -m all_hard_categories_plan.ahc.profile_corpus \\
    --data <path.parquet|.jsonl> \\
    [--model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16]

Reports overall + per-category (p50, p90, p95, p99, max) + recommended max_seq.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd

from .train_sft import BOXED_SUFFIX, format_row


def _percentile(xs: list[int], p: float) -> int:
    if not xs:
        return 0
    s = sorted(xs)
    k = (len(s) - 1) * p / 100.0
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return s[f]
    return int(s[f] + (s[c] - s[f]) * (k - f))


def profile(data_path: Path, model: str = "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16") -> dict:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)

    if data_path.suffix == ".parquet":
        df = pd.read_parquet(data_path)
    elif data_path.suffix == ".jsonl":
        df = pd.read_json(data_path, lines=True)
    else:
        raise ValueError(f"unsupported: {data_path.suffix}")

    print(f"Profiling {len(df)} rows from {data_path}")
    has_completion = "completion" in df.columns
    print(f"completion column present: {has_completion}")

    by_cat: dict[str, list[int]] = {}
    overall: list[int] = []

    for _, row in df.iterrows():
        rdict = row.to_dict()
        f = format_row(rdict)
        messages = [{"role": "user", "content": f["user_text"]}]
        prompt_prefix = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
        full_text = prompt_prefix + f["assistant_text"] + (tok.eos_token or "")
        ids = tok(full_text, add_special_tokens=False)["input_ids"]
        L = len(ids)
        cat = rdict.get("category", "unknown")
        by_cat.setdefault(cat, []).append(L)
        overall.append(L)

    def _stats(xs: list[int]) -> dict:
        return {
            "n": len(xs),
            "min": min(xs) if xs else 0,
            "p50": _percentile(xs, 50),
            "p90": _percentile(xs, 90),
            "p95": _percentile(xs, 95),
            "p99": _percentile(xs, 99),
            "max": max(xs) if xs else 0,
            "mean": int(sum(xs) / len(xs)) if xs else 0,
        }

    overall_stats = _stats(overall)
    rec = math.ceil(overall_stats["p99"] / 256) * 256

    print(f"\n{'='*90}")
    print(f"OVERALL ({overall_stats['n']} rows)")
    print(f"{'='*90}")
    print(f"  min={overall_stats['min']}  p50={overall_stats['p50']}  p90={overall_stats['p90']}  p95={overall_stats['p95']}  p99={overall_stats['p99']}  max={overall_stats['max']}  mean={overall_stats['mean']}")
    print(f"  RECOMMENDED max_seq = ceil(p99/256)*256 = {rec}")

    print(f"\n{'='*90}")
    print(f"PER-CATEGORY")
    print(f"{'='*90}")
    print(f"  {'category':30s} {'n':>5s} {'p50':>6s} {'p90':>6s} {'p95':>6s} {'p99':>6s} {'max':>6s}")
    for cat in sorted(by_cat):
        s = _stats(by_cat[cat])
        print(f"  {cat:30s} {s['n']:>5d} {s['p50']:>6d} {s['p90']:>6d} {s['p95']:>6d} {s['p99']:>6d} {s['max']:>6d}")

    return {
        "overall": overall_stats,
        "by_category": {c: _stats(xs) for c, xs in by_cat.items()},
        "recommended_max_seq": rec,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--model", default="nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16")
    args = ap.parse_args()
    profile(args.data, args.model)


if __name__ == "__main__":
    main()
