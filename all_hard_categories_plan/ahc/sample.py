"""K-sample baseline generator for RAFT-style self-distillation.

Given a corpus of puzzle prompts + gold answers, sample K candidates per
prompt from the baseline (or any) model with non-zero temperature, then
record (prompt, gold, completion, extracted, correct) per sample. Downstream
`filter.py` keeps only correct samples and produces a training parquet.

Why this exists: A1 axis taught us that training on bare `prompt -> \\boxed{answer}`
collapses Nemotron's reasoning. RAFT instead trains on `prompt -> full_correct_CoT`,
which preserves the reasoning step. This sampler harvests the model's own
correct CoTs from a large pool. Categories where baseline is 0% (cipher,
cryptarithm) yield zero positives via self-RAFT and need teacher distillation.

Output JSONL row schema:
  {id, category, prompt, gold_answer, sample_idx, completion, extracted, correct}
One row per (prompt × K samples).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from .score import compare, extract_boxed


BOXED_SUFFIX = "\nPlease put your final answer inside \\boxed{}. For example: \\boxed{your answer}"
ASSISTANT_PREFIX = "Therefore, the final answer is \\boxed{"


def _load_split(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix == ".csv":
        return pd.read_csv(path)
    if path.suffix == ".jsonl":
        return pd.read_json(path, lines=True)
    raise ValueError(f"unsupported split format: {path.suffix}")


def sample_corpus(
    split_path: Path,
    output_jsonl: Path,
    model: str = "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16",
    k: int = 8,
    temperature: float = 0.7,
    top_p: float = 0.95,
    max_tokens: int = 2048,
    gpu_memory_utilization: float = 0.80,
) -> dict:
    """Run K-sample generation on the baseline model. Writes per-sample JSONL.

    Returns a summary dict with per-category positive yield.
    """
    from vllm import LLM, SamplingParams

    df = _load_split(split_path)
    if "category" not in df.columns:
        df["category"] = "unknown"
    if "answer" in df.columns:
        df["answer"] = df["answer"].astype(str)

    print(f"Loaded {len(df)} prompts from {split_path}; categories: {df['category'].value_counts().to_dict()}")

    llm = LLM(
        model=model,
        trust_remote_code=True,
        gpu_memory_utilization=gpu_memory_utilization,
    )
    tok = llm.get_tokenizer()

    full_prompts = []
    for p in df["prompt"]:
        msgs = [{"role": "user", "content": p + BOXED_SUFFIX}]
        text = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
        full_prompts.append(text + ASSISTANT_PREFIX)

    sp = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        n=k,
    )
    print(f"Sampling K={k} per prompt at temp={temperature}, max_tokens={max_tokens}")
    t0 = time.time()
    outs = llm.generate(full_prompts, sp)
    wall = time.time() - t0
    print(f"Sampling wall: {wall:.0f}s ({wall/len(df):.2f}s/prompt)")

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    summary = {"per_category": {}, "total_samples": 0, "total_positives": 0, "wall_seconds": wall}
    with open(output_jsonl, "w") as f:
        for i, row in df.iterrows():
            for j, s in enumerate(outs[i].outputs):
                completion = ASSISTANT_PREFIX + s.text
                ext = extract_boxed(completion)
                ok = ext is not None and compare(ext, str(row["answer"]))
                rec = {
                    "id": row["id"],
                    "category": row["category"],
                    "prompt": row["prompt"],
                    "gold_answer": str(row["answer"]),
                    "sample_idx": j,
                    "completion": completion,
                    "extracted": ext,
                    "correct": ok,
                }
                f.write(json.dumps(rec) + "\n")
                cat = row["category"]
                if cat not in summary["per_category"]:
                    summary["per_category"][cat] = {"samples": 0, "positives": 0, "prompts": set()}
                summary["per_category"][cat]["samples"] += 1
                summary["per_category"][cat]["prompts"].add(row["id"])
                summary["total_samples"] += 1
                if ok:
                    summary["per_category"][cat]["positives"] += 1
                    summary["total_positives"] += 1

    # Convert sets to counts
    for cat, d in summary["per_category"].items():
        d["unique_prompts"] = len(d["prompts"])
        del d["prompts"]
        d["positive_rate"] = d["positives"] / d["samples"] if d["samples"] else 0.0
        # Per-prompt recall: fraction of prompts that produced >=1 positive
        # (computed in filter step)

    print("\nSummary by category:")
    print(f"  {'category':30s} {'samples':>10s} {'positives':>10s} {'rate':>8s}")
    for cat, d in summary["per_category"].items():
        print(f"  {cat:30s} {d['samples']:>10d} {d['positives']:>10d} {d['positive_rate']*100:>7.2f}%")
    print(f"\n  total samples: {summary['total_samples']}, positives: {summary['total_positives']} ({summary['total_positives']/summary['total_samples']*100:.2f}%)")

    summary_path = output_jsonl.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True, help="JSONL output path")
    ap.add_argument("--model", default="nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    args = ap.parse_args()

    sample_corpus(
        split_path=args.split,
        output_jsonl=args.output,
        model=args.model,
        k=args.k,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )


if __name__ == "__main__":
    main()
