"""Eval harness: run a model on a split CSV and dump eval.json with Wilson CI.

Backends:
- `hf_backend(model_id, adapter_path)` — transformers + peft, Mac-friendly.
- `vllm_backend(model_id, adapter_path, tensor_parallel_size)` — preferred on home rig.
- Any callable `backend_fn(prompts, **kwargs) -> list[str]` works (used in tests).

Eval JSON shape:
{
  "exp_id": "...",
  "split_csv": "...",
  "n_total": int,
  "n_correct": int,
  "accuracy": float,
  "wilson_low": float, "wilson_high": float,
  "per_operator": {op: {n_total, n_correct, accuracy, wilson_low, wilson_high}},
  "wall_seconds": float,
  "preds": [{id, pred, gold, operator, subtype, completion, correct}, ...]
}
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Callable

from .score import extract_boxed, score_split
from .verifier import is_correct


# Kaggle-compatible boxed-suffix instruction (matches cipher_plan and our SFT trainer).
BOXED_SUFFIX = (
    "\nPlease put your final answer inside `\\boxed{}`. "
    "For example: `\\boxed{your answer}`"
)


def _load_split(path: str) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f))


def _apply_chat_template(prompts: list[str], model_id: str, enable_thinking: bool = False) -> list[str]:
    """Wrap each prompt with user role + BOXED_SUFFIX and apply the model's
    chat template. Mirrors cipher_plan/inference/run_inference.py."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    out: list[str] = []
    for p in prompts:
        msgs = [{"role": "user", "content": p + BOXED_SUFFIX}]
        try:
            wrapped = tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking,
            )
        except Exception:
            wrapped = p + BOXED_SUFFIX
        out.append(wrapped)
    return out


def run_eval(
    split_csv: str,
    out_json: str,
    backend_fn: Callable[..., list[str]],
    exp_id: str,
    max_new_tokens: int = 1024,
    temperature: float = 0.0,
    *,
    apply_chat_template: bool = False,
    model_id_for_template: str | None = None,
    enable_thinking: bool = False,
) -> dict:
    rows = _load_split(split_csv)
    raw_prompts = [r["prompt"] for r in rows]
    if apply_chat_template:
        if model_id_for_template is None:
            raise ValueError("model_id_for_template required when apply_chat_template=True")
        prompts = _apply_chat_template(raw_prompts, model_id_for_template, enable_thinking=enable_thinking)
    else:
        prompts = raw_prompts
    t0 = time.time()
    completions = backend_fn(prompts, max_new_tokens=max_new_tokens, temperature=temperature)
    wall_s = time.time() - t0
    assert len(completions) == len(prompts), f"{len(completions)} != {len(prompts)}"

    preds: list[dict] = []
    for r, c in zip(rows, completions):
        boxed = extract_boxed(c) or ""
        preds.append({
            "id": r["id"],
            "pred": boxed,
            "gold": r["answer"],
            "operator": r.get("probe_operator", r.get("operator_family", "<unknown>")),
            "subtype": r.get("subtype", "<unknown>"),
            "completion": c,
            "correct": is_correct(boxed, r["answer"]),
        })

    summary = score_split(preds)
    summary.update({
        "exp_id": exp_id,
        "split_csv": split_csv,
        "wall_seconds": wall_s,
        "preds": preds,
    })

    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(summary, indent=2))
    return summary


def hf_backend(model_id: str, adapter_path: str | None, device_map: str = "auto"):
    """transformers + peft generate. Slow but works on Mac/CPU/single GPU."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, device_map=device_map, torch_dtype="auto")
    if adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()

    def _call(prompts, max_new_tokens=1024, temperature=0.0):
        outs = []
        for p in prompts:
            inputs = tok(p, return_tensors="pt").to(model.device)
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
                temperature=max(temperature, 1e-6),
            )
            outs.append(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
        return outs
    return _call


def vllm_backend(
    model_id: str,
    adapter_path: str | None = None,
    tensor_parallel_size: int = 1,
    gpu_memory_utilization: float = 0.9,
    max_model_len: int | None = None,
    max_num_seqs: int | None = None,
):
    """vLLM-backed generate. Preferred on home rig (5090/4090)."""
    from vllm import LLM, SamplingParams

    enable_lora = adapter_path is not None
    llm_kwargs = {
        "model": model_id,
        "tensor_parallel_size": tensor_parallel_size,
        "gpu_memory_utilization": gpu_memory_utilization,
        "enable_lora": enable_lora,
    }
    if enable_lora:
        llm_kwargs["max_lora_rank"] = 64
    if max_model_len:
        llm_kwargs["max_model_len"] = max_model_len
    if max_num_seqs:
        llm_kwargs["max_num_seqs"] = max_num_seqs
    llm = LLM(**llm_kwargs)

    def _call(prompts, max_new_tokens=1024, temperature=0.0):
        sp = SamplingParams(max_tokens=max_new_tokens, temperature=temperature)
        if enable_lora:
            from vllm.lora.request import LoRARequest
            lora_req = LoRARequest("adapter", 1, adapter_path)
            outs = llm.generate(prompts, sp, lora_request=lora_req)
        else:
            outs = llm.generate(prompts, sp)
        return [o.outputs[0].text for o in outs]
    return _call


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exp-id", required=True)
    ap.add_argument("--model", default="nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--backend", choices=["hf", "vllm"], default="vllm")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--tensor-parallel-size", type=int, default=1)
    ap.add_argument("--max-model-len", type=int, default=None)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    ap.add_argument("--max-num-seqs", type=int, default=None,
                    help="Cap vLLM max_num_seqs (default 256). Lower on memory-constrained GPUs.")
    ap.add_argument("--chat-template", action="store_true",
                    help="Wrap each prompt with the model's chat template + BOXED_SUFFIX. "
                         "Required when evaluating an adapter trained with chat-template-formatted data.")
    ap.add_argument("--enable-thinking", action="store_true",
                    help="When --chat-template is set, enable_thinking=True passed to apply_chat_template.")
    args = ap.parse_args()

    if args.backend == "hf":
        backend_fn = hf_backend(args.model, args.adapter)
    else:
        backend_fn = vllm_backend(
            args.model, args.adapter,
            tensor_parallel_size=args.tensor_parallel_size,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=args.max_model_len,
            max_num_seqs=args.max_num_seqs,
        )
    summary = run_eval(
        args.split, args.out, backend_fn, args.exp_id,
        max_new_tokens=args.max_new_tokens, temperature=args.temperature,
        apply_chat_template=args.chat_template,
        model_id_for_template=args.model if args.chat_template else None,
        enable_thinking=args.enable_thinking,
    )
    print(f"{args.exp_id}: acc={summary['accuracy']:.4f} "
          f"[wilson lo={summary['wilson_low']:.4f}, hi={summary['wilson_high']:.4f}] "
          f"({summary['n_correct']}/{summary['n_total']}) "
          f"wall={summary['wall_seconds']:.1f}s")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
