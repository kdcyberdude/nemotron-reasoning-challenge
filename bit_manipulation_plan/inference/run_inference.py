"""vLLM bit_manipulation inference, mirroring Kaggle inference parameters.

Loads a base model (and optionally a LoRA adapter), runs greedy generation on a
CSV of (id, prompt, [answer]) rows, and writes a JSON result file:
  {
    "model": "...",
    "adapter": "..." | null,
    "eval_set": "...",
    "params": {...},
    "predictions": [{"id":..., "raw_output":..., "extracted":..., "answer":...}, ...],
    "score": {"n_total":..., "n_correct":..., "accuracy":..., "wilson_lower":..., "wilson_upper":...}
  }

Self-consistency (axis 1.1): pass --n-samples N --temperature 0.7 --vote majority.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Optional

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from bit_manipulation_plan.bitman.eval import (  # noqa: E402
    Prediction,
    extract_boxed_answer,
    score_predictions,
)

csv.field_size_limit(sys.maxsize)


KAGGLE_PARAMS = {
    "temperature": 0.0,
    "top_p": 1.0,
    "max_tokens": 7680,
    "max_model_len": 8192,
}

BOXED_SUFFIX = (
    "\nPlease put your final answer inside `\\boxed{}`. "
    "For example: `\\boxed{your answer}`"
)


def majority_vote(extracted: list[Optional[str]]) -> Optional[str]:
    """Pick the most common non-None extraction. Tie-broken by first occurrence."""
    valid = [e for e in extracted if e is not None]
    if not valid:
        return None
    counts = Counter(valid)
    top_count = max(counts.values())
    # Preserve first-occurrence order on ties
    for e in valid:
        if counts[e] == top_count:
            return e
    return valid[0]


def build_prompts(
    raw_prompts: list[str], tokenizer, prompt_suffix: Optional[str] = None
) -> list[str]:
    result = []
    extra = ("\n" + prompt_suffix) if prompt_suffix else ""
    for prompt in raw_prompts:
        user_content = prompt + extra + BOXED_SUFFIX
        try:
            prompt_text = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_content}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
        except Exception:
            prompt_text = user_content
        result.append(prompt_text)
    return result


def load_eval_set(path: Path, limit: Optional[int] = None) -> list[dict]:
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if limit is not None:
        rows = rows[:limit]
    return rows


def run(
    *,
    model_path: str,
    adapter_path: Optional[str],
    eval_set: Path,
    output: Path,
    gpu_id: int,
    temperature: float,
    top_p: float,
    max_tokens: int,
    max_model_len: int,
    n_samples: int,
    vote: str,
    limit: Optional[int],
    tensor_parallel_size: int = 1,
    no_score: bool = False,
    prompt_suffix: Optional[str] = None,
    max_num_seqs: int = 64,
    gpu_memory_utilization: float = 0.85,
    enable_prefix_caching: bool = True,
) -> None:
    import os

    if gpu_id >= 0:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(gpu_id))
    from vllm import LLM, SamplingParams  # noqa: PLC0415

    lora_request = None
    if adapter_path is not None:
        from vllm.lora.request import LoRARequest  # noqa: PLC0415

        lora_request = LoRARequest("bitman_adapter", 1, adapter_path)

    llm = LLM(
        model=model_path,
        enable_lora=adapter_path is not None,
        max_lora_rank=128,
        max_model_len=max_model_len,
        dtype="auto",
        gpu_memory_utilization=gpu_memory_utilization,
        tensor_parallel_size=tensor_parallel_size,
        trust_remote_code=True,
        enable_prefix_caching=enable_prefix_caching,
        enable_chunked_prefill=True,
        max_num_seqs=max_num_seqs,
    )

    sp = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        n=n_samples,
    )

    rows = load_eval_set(eval_set, limit=limit)
    tokenizer = llm.get_tokenizer()
    prompts = build_prompts(
        [r["prompt"] for r in rows], tokenizer, prompt_suffix=prompt_suffix
    )

    outputs = llm.generate(prompts, sp, lora_request=lora_request)
    predictions = []
    for row, out in zip(rows, outputs):
        samples_text = [o.text for o in out.outputs]
        samples_extracted = [extract_boxed_answer(t) for t in samples_text]
        if n_samples == 1 or vote == "first":
            final = samples_extracted[0] if samples_extracted else None
        elif vote == "majority":
            final = majority_vote(samples_extracted)
        else:
            raise ValueError(f"Unknown vote method: {vote}")
        predictions.append({
            "id": row["id"],
            "answer": row.get("answer", ""),
            "extracted": final or "",
            "samples_extracted": samples_extracted,
            "n_samples": n_samples,
            # Keep first sample's raw output for failure inspection (saves space vs. all)
            "raw_output_first": samples_text[0] if samples_text else "",
        })

    params = {
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "max_model_len": max_model_len,
        "n_samples": n_samples,
        "vote": vote,
        "prompt_suffix": prompt_suffix,
    }
    result: dict = {
        "model": model_path,
        "adapter": adapter_path,
        "eval_set": str(eval_set),
        "params": params,
        "predictions": predictions,
    }
    if not no_score and all(p.get("answer") for p in predictions):
        pred_objs = [
            Prediction(id=p["id"], answer=p["answer"], prediction=p["extracted"] or "")
            for p in predictions
        ]
        result["score"] = score_predictions(pred_objs)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as f:
        json.dump(result, f, indent=2)
    print(f"Wrote {len(predictions)} predictions to {output}")
    if "score" in result:
        s = result["score"]
        print(
            f"Accuracy: {s['accuracy']:.4f}  "
            f"Wilson [{s['wilson_lower']:.4f}, {s['wilson_upper']:.4f}]  "
            f"({s['n_correct']}/{s['n_total']})"
        )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="HF path or local dir to base model")
    p.add_argument("--adapter", default=None, help="LoRA adapter dir (optional)")
    p.add_argument(
        "--eval-set",
        default=str(REPO / "bit_manipulation_plan" / "eval" / "held_out_real.csv"),
    )
    p.add_argument("--output", required=True)
    p.add_argument("--gpu-id", type=int, default=0, help="CUDA device id; -1 inherits env")
    p.add_argument("--tensor-parallel-size", type=int, default=1)
    p.add_argument("--temperature", type=float, default=KAGGLE_PARAMS["temperature"])
    p.add_argument("--top-p", type=float, default=KAGGLE_PARAMS["top_p"])
    p.add_argument("--max-tokens", type=int, default=KAGGLE_PARAMS["max_tokens"])
    p.add_argument("--max-model-len", type=int, default=KAGGLE_PARAMS["max_model_len"])
    p.add_argument("--n-samples", type=int, default=1, help="Samples per prompt (axis 1.1)")
    p.add_argument("--vote", choices=["first", "majority"], default="first")
    p.add_argument("--limit", type=int, default=None, help="Process only first N rows (smoke)")
    p.add_argument(
        "--prompt-suffix",
        default=None,
        help="String appended to each user message before BOXED_SUFFIX (axis 1.2/1.5)",
    )
    p.add_argument("--max-num-seqs", type=int, default=64, help="vLLM concurrent-request cap")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument(
        "--no-prefix-caching",
        action="store_true",
        help="Disable prefix caching (workaround for Mamba/Nemotron-H stability)",
    )
    p.add_argument("--no-score", action="store_true")
    args = p.parse_args(argv)
    run(
        model_path=args.model,
        adapter_path=args.adapter,
        eval_set=Path(args.eval_set),
        output=Path(args.output),
        gpu_id=args.gpu_id,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        max_model_len=args.max_model_len,
        n_samples=args.n_samples,
        vote=args.vote,
        limit=args.limit,
        tensor_parallel_size=args.tensor_parallel_size,
        no_score=args.no_score,
        prompt_suffix=args.prompt_suffix,
        max_num_seqs=args.max_num_seqs,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enable_prefix_caching=not args.no_prefix_caching,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
