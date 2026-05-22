#!/usr/bin/env python3
"""Merge a PEFT LoRA adapter into a Nemotron-H base model and save a full HF checkpoint.

Example (tinker Kaggle adapter → merged 30B):
  CUDA_VISIBLE_DEVICES=2,3,5 uv run python scripts/merge_lora_adapter.py \\
    --base-model nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 \\
    --adapter submissions/kaggle-tinker-adapter \\
    --output-dir models/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16-tinker-merged
"""
from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path


def resolve_base_model_path(base_model: str) -> str:
    """Prefer a local snapshot; fall back to HF id (uses HUGGINGFACE_HUB_CACHE)."""
    p = Path(base_model)
    if p.is_dir() and (p / "model.safetensors.index.json").is_file():
        return str(p.resolve())
    if p.is_dir() and (p / "config.json").is_file():
        return str(p.resolve())
    repo = Path(__file__).resolve().parents[1]
    local = repo / "models" / "NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"
    if local.is_dir() and (local / "model.safetensors.index.json").is_file():
        return str(local)
    return base_model


def parse_args() -> argparse.Namespace:
    repo = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description="Merge LoRA adapter into base Nemotron-H weights.")
    p.add_argument(
        "--base-model",
        default=str(repo / "models" / "NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"),
        help="Local model dir or HF id. Default: repo models/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16.",
    )
    p.add_argument(
        "--adapter",
        type=Path,
        default=repo / "submissions" / "kaggle-tinker-adapter",
        help="PEFT adapter directory (adapter_config.json + adapter_model.safetensors).",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=repo / "models" / "NVIDIA-Nemotron-3-Nano-30B-A3B-BF16-tinker-merged",
        help="Where to write the merged full model.",
    )
    p.add_argument(
        "--max-memory",
        default=None,
        help='Optional per-GPU cap for device_map, e.g. "0:22GiB,1:22GiB,2:22GiB".',
    )
    return p.parse_args()


def _parse_max_memory(spec: str | None) -> dict | None:
    if not spec:
        return None
    out: dict = {}
    for part in spec.split(","):
        idx_s, cap = part.split(":", 1)
        out[int(idx_s)] = cap.strip()
    return out


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    args = parse_args()
    adapter = args.adapter.resolve()
    if not (adapter / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Missing adapter_config.json in {adapter}")
    if not (adapter / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(f"Missing adapter_model.safetensors in {adapter}")

    import torch
    from accelerate import init_empty_weights
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    max_memory = _parse_max_memory(args.max_memory)
    n_gpus = torch.cuda.device_count()
    print(f"CUDA devices visible: {n_gpus}")
    if n_gpus == 0:
        raise RuntimeError("No CUDA GPUs visible — set CUDA_VISIBLE_DEVICES before running.")

    base_model = resolve_base_model_path(args.base_model)
    if not Path(base_model).is_dir() or not (Path(base_model) / "model.safetensors.index.json").is_file():
        raise FileNotFoundError(
            f"Base weights not found at {base_model}. "
            "Expected model.safetensors.index.json (full ~59GB download). "
            "On this machine the May-12 copy under models/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 "
            "had weights removed; resume with: "
            "HUGGINGFACE_HUB_CACHE=/alex/hub/ hf download nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 "
            f"--local-dir {repo / 'models' / 'NVIDIA-Nemotron-3-Nano-30B-A3B-BF16'}"
        )

    print(f"Base model: {base_model}")
    print(f"Adapter:    {adapter}")
    print(f"Output:     {output_dir}")
    if os.environ.get("HUGGINGFACE_HUB_CACHE"):
        print(f"HF cache:   {os.environ['HUGGINGFACE_HUB_CACHE']}")

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs: dict = {
        "torch_dtype": torch.bfloat16,
        "trust_remote_code": True,
        "attn_implementation": "eager",
        "use_mamba_kernels": False,
        "low_cpu_mem_usage": True,
    }
    if n_gpus >= 2:
        load_kwargs["device_map"] = "auto"
        if max_memory:
            load_kwargs["max_memory"] = max_memory

    print("Loading base model …")
    base = AutoModelForCausalLM.from_pretrained(base_model, **load_kwargs)
    print("Loading adapter …")
    model = PeftModel.from_pretrained(base, str(adapter), is_trainable=False)
    model.eval()

    print("Merging LoRA into base weights …")
    merged = model.merge_and_unload()

    del model, base
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if hasattr(merged, "generation_config") and merged.generation_config is not None:
        merged.generation_config.do_sample = True

    _orig_tied = getattr(merged, "_tied_weights_keys", None)
    merged._tied_weights_keys = []
    try:
        print(f"Saving merged model to {output_dir} …")
        merged.save_pretrained(str(output_dir), safe_serialization=True)
    finally:
        if _orig_tied is not None:
            merged._tied_weights_keys = _orig_tied

    tokenizer.save_pretrained(str(output_dir))
    merged.config._name_or_path = str(output_dir)
    merged.config.save_pretrained(str(output_dir))

    print("Done.")
    print(f"Merged checkpoint: {output_dir}")


if __name__ == "__main__":
    main()
