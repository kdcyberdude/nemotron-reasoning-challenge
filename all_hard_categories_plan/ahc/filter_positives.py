"""Filter sampled JSONL to keep only correct samples; emit training parquet.

Input: per-sample JSONL from sample.py (rows with id, category, prompt,
gold_answer, completion, correct).

Output: training parquet with columns {id, category, prompt, answer, completion}.
The `completion` column is the model's full CoT response (from the suffix
onwards) that ended in a `\\boxed{}` matching gold. Used by train_sft.py
when load_rows() detects a `completion` column it uses that as the
assistant_text instead of synthesising `\\boxed{answer}`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def filter_to_training_parquet(
    sampled_jsonl: Path,
    output_parquet: Path,
    keep_top_k_per_prompt: int | None = 1,
) -> dict:
    """Read sampled JSONL, keep only correct samples, write training parquet.

    keep_top_k_per_prompt: if set, keep at most K correct samples per prompt
    (useful for de-duplicating: K=1 keeps the first correct sample per prompt;
    K=None keeps all).
    """
    rows = [json.loads(l) for l in open(sampled_jsonl)]
    positives = [r for r in rows if r.get("correct")]

    summary = {"input_samples": len(rows), "positives_found": len(positives), "by_category": {}}
    for r in rows:
        c = r["category"]
        if c not in summary["by_category"]:
            summary["by_category"][c] = {"samples": 0, "positives": 0, "unique_prompts": set(), "prompts_with_positive": set()}
        summary["by_category"][c]["samples"] += 1
        summary["by_category"][c]["unique_prompts"].add(r["id"])
        if r.get("correct"):
            summary["by_category"][c]["positives"] += 1
            summary["by_category"][c]["prompts_with_positive"].add(r["id"])

    if keep_top_k_per_prompt is not None:
        kept_per_prompt: dict[str, int] = {}
        kept = []
        for r in positives:
            cnt = kept_per_prompt.get(r["id"], 0)
            if cnt < keep_top_k_per_prompt:
                kept.append(r)
                kept_per_prompt[r["id"]] = cnt + 1
        positives = kept

    df = pd.DataFrame([
        {
            "id": r["id"],
            "category": r["category"],
            "prompt": r["prompt"],
            "answer": r["gold_answer"],
            "completion": r["completion"],
        }
        for r in positives
    ])
    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_parquet, index=False)
    summary["kept_for_training"] = len(df)

    print(f"\nFiltered {len(rows)} samples -> {len(df)} training rows (kept {keep_top_k_per_prompt or 'all'} per prompt)")
    print(f"\n{'category':30s} {'samples':>9s} {'positives':>9s} {'unique_prompts':>15s} {'prompts_with_+ve':>17s} {'recall@K':>9s}")
    for c in sorted(summary["by_category"]):
        d = summary["by_category"][c]
        n_unique = len(d["unique_prompts"])
        n_with_pos = len(d["prompts_with_positive"])
        recall = n_with_pos / n_unique if n_unique else 0.0
        print(f"{c:30s} {d['samples']:>9d} {d['positives']:>9d} {n_unique:>15d} {n_with_pos:>17d} {recall*100:>8.2f}%")
        d["unique_prompts"] = n_unique
        d["prompts_with_positive"] = n_with_pos
        d["recall_at_k"] = recall

    print(f"\nWrote {output_parquet}")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True, help="JSONL output from sample.py")
    ap.add_argument("--output", type=Path, required=True, help="Training parquet path")
    ap.add_argument("--keep-top-k-per-prompt", type=int, default=1, help="Keep at most this many positives per prompt; -1 for all")
    args = ap.parse_args()
    k = None if args.keep_top_k_per_prompt < 0 else args.keep_top_k_per_prompt
    filter_to_training_parquet(args.input, args.output, keep_top_k_per_prompt=k)


if __name__ == "__main__":
    main()
