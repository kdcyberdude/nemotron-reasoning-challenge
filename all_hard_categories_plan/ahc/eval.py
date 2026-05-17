"""Multi-category eval harness. HF + vLLM + Mock backends. Writes eval.json.

Protocol (corrected 2026-05-15 to match cipher_plan + Kaggle):
  user content   = puzzle_prompt + BOXED_SUFFIX
  chat template  = enable_thinking=True + add_generation_prompt=True
  assistant text = generated freely by model (no suffix injection)
  answer extraction = last `\\boxed{...}` from generated text

Earlier versions of this module appended `Therefore, the final answer is
\\boxed{` after the chat template (which ends with `<think>\\n`). That
forced the model to commit INSIDE the open think block, short-circuiting
reasoning. Diagnosed in EXP-suffix-AB; aligned protocol to cipher_plan/
build_prompts in 2026-05-15 update.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import pandas as pd

from .score import compare, extract_boxed, score_split

BOXED_SUFFIX = "\nPlease put your final answer inside \\boxed{}. For example: \\boxed{your answer}"


class Backend(Protocol):
    name: str

    def generate(self, prompts: list[str], max_tokens: int, temperature: float) -> list[str]:
        ...


@dataclass
class MockBackend:
    """Dict lookup for tests. completions: prompt -> completion text."""
    completions: dict[str, str]
    name: str = "mock"

    def generate(self, prompts: list[str], max_tokens: int = 7680, temperature: float = 0.0) -> list[str]:
        return [self.completions.get(p, "") for p in prompts]


def _load_split(split: Path) -> pd.DataFrame:
    if split.suffix == ".parquet":
        return pd.read_parquet(split)
    if split.suffix == ".csv":
        return pd.read_csv(split)
    raise ValueError(f"unsupported split format: {split.suffix}")


def run_eval(
    split: Path,
    backend: Backend,
    output: Path,
    exp_id: str,
    max_tokens: int = 7680,
    temperature: float = 0.0,
    store_per_row: bool = False,
) -> dict:
    df = _load_split(split)
    prompts = df["prompt"].tolist()
    started = time.time()
    completions = backend.generate(prompts, max_tokens=max_tokens, temperature=temperature)
    wall = time.time() - started

    rows: list[dict] = []
    for i, row in df.iterrows():
        completion = completions[i] if i < len(completions) else ""
        extracted = extract_boxed(completion)
        ok = extracted is not None and compare(extracted, row["answer"])
        rows.append({
            "id": row["id"],
            "category": row["category"],
            "answer": row["answer"],
            "model_output": completion,
            "extracted": extracted,
            "correct": ok,
        })

    summary = score_split(rows)
    summary["exp_id"] = exp_id
    summary["backend"] = backend.name
    summary["wall_seconds"] = wall
    summary["split"] = str(split)
    if store_per_row:
        summary["rows"] = rows

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2))
    return summary


# --- Lazy backends (HF + vLLM) ---


def make_hf_backend(model: str, adapter: str | None = None, device_map: str = "auto") -> Backend:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch

    tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    mdl = AutoModelForCausalLM.from_pretrained(
        model, torch_dtype=torch.bfloat16, device_map=device_map, trust_remote_code=True
    )
    if adapter:
        from peft import PeftModel

        mdl = PeftModel.from_pretrained(mdl, adapter)
    mdl.eval()

    @dataclass
    class HFBackend:
        name: str = f"hf:{model}" + (f"+{adapter}" if adapter else "")

        def generate(self, prompts: list[str], max_tokens: int = 7680, temperature: float = 0.0) -> list[str]:
            outputs = []
            for p in prompts:
                msgs = [{"role": "user", "content": p + BOXED_SUFFIX}]
                text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
                inputs = tok(text, return_tensors="pt").to(mdl.device)
                with torch.no_grad():
                    out = mdl.generate(
                        **inputs, max_new_tokens=max_tokens, do_sample=False, temperature=temperature or 1.0,
                        pad_token_id=tok.eos_token_id,
                    )
                gen = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
                outputs.append(gen)
            return outputs

    return HFBackend()


def make_vllm_backend(model: str, adapter: str | None = None, gpu_memory_utilization: float = 0.80, max_loras: int = 1, max_num_seqs: int | None = None) -> Backend:
    """Build a vLLM backend.

    NOTE: gpu_memory_utilization defaults to 0.80 (was 0.9). Empirically,
    Nemotron-H + LoRA at 0.9 silently OOM-killed the engine on first prefill
    when batched with 800+ prompts (observed in JOB-AHC-A1-* eval crashes).
    A minimal reproducer at 0.80 succeeded; 0.85 may also work but 0.80
    leaves comfortable headroom.
    """
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    llm_kwargs: dict = dict(
        model=model, trust_remote_code=True, gpu_memory_utilization=gpu_memory_utilization,
        enable_lora=bool(adapter), max_lora_rank=32 if adapter else None,
        max_loras=max_loras if adapter else 1,
    )
    if max_num_seqs is not None:
        llm_kwargs["max_num_seqs"] = max_num_seqs
    llm = LLM(**llm_kwargs)
    lora_req = LoRARequest("ahc_adapter", 1, adapter) if adapter else None

    @dataclass
    class VLLMBackend:
        name: str = f"vllm:{model}" + (f"+{adapter}" if adapter else "")

        def generate(self, prompts: list[str], max_tokens: int = 7680, temperature: float = 0.0) -> list[str]:
            sp = SamplingParams(temperature=temperature, max_tokens=max_tokens, top_p=1.0)
            tok = llm.get_tokenizer()
            full_prompts = []
            for p in prompts:
                msgs = [{"role": "user", "content": p + BOXED_SUFFIX}]
                text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
                full_prompts.append(text)
            outs = llm.generate(full_prompts, sp, lora_request=lora_req)
            return [o.outputs[0].text for o in outs]

    return VLLMBackend()


# --- CLI ---


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--exp-id", type=str, required=True)
    ap.add_argument("--backend", choices=["hf", "vllm", "mock"], required=True)
    ap.add_argument("--model", type=str, default="nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16")
    ap.add_argument("--adapter", type=str, default=None)
    ap.add_argument("--max-tokens", type=int, default=7680)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--store-per-row", action="store_true")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.80, help="vLLM only; lower for headroom under LoRA")
    ap.add_argument("--max-num-seqs", type=int, default=None, help="vLLM only; limit concurrent sequences to avoid KV cache OOM on 4090")
    args = ap.parse_args()

    if args.backend == "mock":
        raise SystemExit("Mock backend is for tests only; use hf or vllm from CLI.")
    if args.backend == "hf":
        backend = make_hf_backend(args.model, args.adapter)
    else:
        backend = make_vllm_backend(args.model, args.adapter, gpu_memory_utilization=args.gpu_memory_utilization, max_num_seqs=args.max_num_seqs)
    run_eval(
        split=args.split, backend=backend, output=args.output, exp_id=args.exp_id,
        max_tokens=args.max_tokens, temperature=args.temperature, store_per_row=args.store_per_row,
    )


if __name__ == "__main__":
    main()
