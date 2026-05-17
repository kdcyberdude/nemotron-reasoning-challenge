"""vLLM-based cipher inference, mirroring Kaggle inference parameters.

Loads a base model (and optionally a LoRA adapter) and runs greedy generation
on a CSV of (id, prompt, [answer]) rows. Writes a JSON result file:
  {
    "model": "...",
    "adapter": "..." | null,
    "eval_set": "...",
    "predictions": [{"id":..., "prediction":..., "answer":...}, ...],
    "score": {...}  # if --score
  }
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from cipher_plan.eval.score import score_predictions  # noqa: E402

csv.field_size_limit(sys.maxsize)


KAGGLE_PARAMS = {
    "temperature": 0.0,
    "top_p": 1.0,
    "max_tokens": 7680,
    "max_model_len": 8192,
}

# Suffix appended to every prompt, matching the Kaggle inference notebook exactly.
BOXED_SUFFIX = (
    "\nPlease put your final answer inside `\\boxed{}`. "
    "For example: `\\boxed{your answer}`"
)


def build_prompts(raw_prompts: list[str], tokenizer) -> list[str]:
    """Apply chat template + BOXED_SUFFIX, mirroring Kaggle's build_prompts."""
    result = []
    for prompt in raw_prompts:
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
        result.append(prompt_text)
    return result


def load_eval_set(path: Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


def run(
    *,
    model_path: str,
    adapter_path: str | None,
    eval_set: Path,
    output: Path,
    gpu_id: int,
    score: bool,
    tensor_parallel_size: int = 1,
    gpu_memory_utilization: float = 0.85,
) -> None:
    # Lazy import vLLM so unit tests / dry-runs without GPU don't fail
    import os

    if gpu_id >= 0:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(gpu_id))
    from vllm import LLM, SamplingParams  # noqa: PLC0415

    lora_request = None
    if adapter_path is not None:
        from vllm.lora.request import LoRARequest  # noqa: PLC0415

        lora_request = LoRARequest("cipher_adapter", 1, adapter_path)

    llm = LLM(
        model=model_path,
        enable_lora=adapter_path is not None,
        max_lora_rank=32,
        max_model_len=KAGGLE_PARAMS["max_model_len"],
        dtype="auto",
        gpu_memory_utilization=gpu_memory_utilization,
        tensor_parallel_size=tensor_parallel_size,
        trust_remote_code=True,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        max_num_seqs=64,
    )

    sp = SamplingParams(
        temperature=KAGGLE_PARAMS["temperature"],
        top_p=KAGGLE_PARAMS["top_p"],
        max_tokens=KAGGLE_PARAMS["max_tokens"],
    )

    rows = load_eval_set(eval_set)
    tokenizer = llm.get_tokenizer()
    prompts = build_prompts([r["prompt"] for r in rows], tokenizer)

    outputs = llm.generate(
        prompts,
        sp,
        lora_request=lora_request,
    )
    predictions = []
    for row, out in zip(rows, outputs):
        text = out.outputs[0].text if out.outputs else ""
        predictions.append({"id": row["id"], "prediction": text, "answer": row.get("answer", "")})

    result: dict = {
        "model": model_path,
        "adapter": adapter_path,
        "eval_set": str(eval_set),
        "predictions": predictions,
    }
    if score and all(r.get("answer") for r in rows):
        result["score"] = score_predictions(predictions)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as f:
        json.dump(result, f, indent=2)
    print(f"Wrote {len(predictions)} predictions to {output}")
    if "score" in result:
        s = result["score"]
        print(f"Accuracy: {s['accuracy']:.4f}  Wilson lower: {s['wilson_lower']:.4f}  ({s['n_correct']}/{s['n']})")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="HF path or local dir to base model")
    p.add_argument("--adapter", default=None, help="LoRA adapter dir (optional)")
    p.add_argument("--eval-set", default=str(REPO / "cipher_plan" / "eval" / "held_out_real.csv"))
    p.add_argument("--output", required=True)
    p.add_argument("--gpu-id", type=int, default=0, help="CUDA device id; -1 to inherit env")
    p.add_argument("--tensor-parallel-size", type=int, default=1)
    p.add_argument("--no-score", action="store_true", help="Skip scoring (no answer column)")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    args = p.parse_args(argv)
    run(
        model_path=args.model,
        adapter_path=args.adapter,
        eval_set=Path(args.eval_set),
        output=Path(args.output),
        gpu_id=args.gpu_id,
        score=not args.no_score,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
