#!/usr/bin/env python3
"""Benchmark Nemotron + LoRA on train.csv with competition-like vLLM settings."""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path

import pandas as pd

BOXED_SUFFIX = (
    "\nPlease put your final answer inside `\\boxed{}`. "
    "For example: `\\boxed{your answer}`"
)


def extract_final_answer(text: str | None) -> str:
    if text is None:
        return "NOT_FOUND"

    matches = re.findall(r"\\boxed\{([^}]*)(?:\}|$)", text)
    if matches:
        non_empty = [m.strip() for m in matches if m.strip()]
        if non_empty:
            return non_empty[-1]
        return matches[-1].strip()

    patterns = [
        r"The final answer is:\s*([^\n]+)",
        r"Final answer is:\s*([^\n]+)",
        r"Final answer\s*[:：]\s*([^\n]+)",
        r"final answer\s*[:：]\s*([^\n]+)",
    ]
    for pattern in patterns:
        found = re.findall(pattern, text, re.IGNORECASE)
        if found:
            return found[-1].strip()

    matches = re.findall(r"-?\d+(?:\.\d+)?", text)
    if matches:
        return matches[-1]

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else "NOT_FOUND"


def verify(stored_answer: str, predicted: str) -> bool:
    stored_answer = stored_answer.strip()
    predicted = predicted.strip()
    try:
        stored_num = float(stored_answer)
        predicted_num = float(predicted)
        return math.isclose(stored_num, predicted_num, rel_tol=1e-2, abs_tol=1e-5)
    except Exception:
        return predicted.lower() == stored_answer.lower()


def load_completed_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    done: set[str] = set()
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            done.add(str(row["id"]))
    return done


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def build_prompts(df: pd.DataFrame, tokenizer) -> list[str]:
    prompts: list[str] = []
    for prompt in df["prompt"].tolist():
        user_content = prompt + BOXED_SUFFIX
        try:
            prompt_text = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_content}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
        except Exception:
            prompt_text = user_content
        prompts.append(prompt_text)
    return prompts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default="nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
    )
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tensor-parallel-size", type=int, default=3)
    parser.add_argument("--max-lora-rank", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=7680)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-num-seqs", type=int, default=64)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--kv-cache-dtype", default="auto")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-lora", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.output_dir / "predictions.jsonl"
    summary_path = args.output_dir / "summary.json"

    df = pd.read_csv(args.train_csv)
    if args.limit > 0:
        df = df.head(args.limit)

    completed = load_completed_ids(results_path) if args.resume else set()
    if completed:
        df = df[~df["id"].astype(str).isin(completed)].reset_index(drop=True)

    if df.empty:
        print("No rows left to run.")
        return

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    llm_kwargs = dict(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        max_num_seqs=args.max_num_seqs,
        gpu_memory_utilization=args.gpu_memory_utilization,
        dtype="auto",
        max_model_len=args.max_model_len,
        trust_remote_code=True,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
    )
    if args.kv_cache_dtype != "auto":
        llm_kwargs["kv_cache_dtype"] = args.kv_cache_dtype
    if not args.no_lora:
        llm_kwargs["enable_lora"] = True
        llm_kwargs["max_lora_rank"] = args.max_lora_rank

    print(f"Loading model {args.model} with TP={args.tensor_parallel_size}")
    llm = LLM(**llm_kwargs)
    sampling_params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
    )
    tokenizer = llm.get_tokenizer()
    prompts = build_prompts(df, tokenizer)
    lora_req = None
    if not args.no_lora:
        lora_req = LoRARequest("adapter", 1, str(args.adapter))

    t0 = time.time()
    outputs = llm.generate(
        prompts,
        sampling_params=sampling_params,
        lora_request=lora_req,
    )
    elapsed = time.time() - t0

    correct = 0
    for row, output in zip(df.itertuples(index=False), outputs):
        raw_text = output.outputs[0].text
        pred = extract_final_answer(raw_text)
        ok = verify(str(row.answer), pred)
        correct += int(ok)
        append_jsonl(
            results_path,
            {
                "id": str(row.id),
                "answer": str(row.answer),
                "prediction": pred,
                "correct": ok,
                "raw_output": raw_text,
            },
        )

    prior_correct = 0
    prior_total = 0
    if args.resume and results_path.exists():
        with results_path.open() as f:
            for line in f:
                rec = json.loads(line)
                prior_total += 1
                prior_correct += int(rec.get("correct", False))

    total = prior_total + len(df)
    total_correct = prior_correct + correct
    summary = {
        "model": args.model,
        "adapter": None if args.no_lora else str(args.adapter),
        "rows_this_run": len(df),
        "rows_total": total,
        "correct_this_run": correct,
        "correct_total": total_correct,
        "accuracy_this_run": correct / len(df) if len(df) else 0.0,
        "accuracy_total": total_correct / total if total else 0.0,
        "elapsed_seconds": elapsed,
        "tensor_parallel_size": args.tensor_parallel_size,
        "max_tokens": args.max_tokens,
        "max_model_len": args.max_model_len,
        "max_num_seqs": args.max_num_seqs,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "kv_cache_dtype": args.kv_cache_dtype,
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
