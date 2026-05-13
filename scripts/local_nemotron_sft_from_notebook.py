#!/usr/bin/env python3
"""
Local port scaffold for `community_code_notebooks/end-to-end-finetuning-for-lb-0-85.ipynb`.

The Kaggle notebook trains Nemotron-3-Nano-30B-A3B with:
  - bf16 base weights on a single ~96 GB GPU (no 4-bit)
  - LoRA (rank 32) on listed projection modules + manual lm_head LoRA
  - max_seq_len 8192, batch 32 with micro_batch 4 (optimizer step per 32 examples)
  - Unsloth gradient checkpointing, eager attention, unsloth_force_compile
  - Patched Mamba fast path + Cut Cross-Entropy (no full vocab logits)
  - Optional MoE expert LoRA tying (Tinker-style)

Defaults here are **local-first** (4-bit base, shorter seq, micro_batch 1). Re-read the
engineering plan in the migration doc / chat before expecting parity with Kaggle.

Single-GPU bring-up:
  python scripts/local_nemotron_sft_from_notebook.py \\
    --model-path /path/to/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 \\
    --corpus-jsonl /path/to/corpus_preprocessed.jsonl \\
    --output-dir ./out_adapter

For multi-GPU, add DDP or DeepSpeed in a second iteration after single-GPU parity;
this file intentionally stays single-process to avoid half-wired distributed + CCE.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class TrainConfig:
    lora_rank: int = 32
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    max_seq_len: int = 4096
    num_steps: int = 1000
    batch_size: int = 8
    micro_batch_size: int = 1
    learning_rate: float = 2e-4
    moe_tie_weights: bool = True
    shuffle_dataset: bool = False


TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "up_proj",
    "down_proj",
    "in_proj",
    "out_proj",
    "lm_head",
]


def _load_examples_from_jsonl(path: str, max_seq_len: int) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    with open(path) as f:
        for line in f:
            rec = json.loads(line.strip())
            tokens = rec["tokens"]
            mask = rec["mask"]
            if len(tokens) > max_seq_len:
                tokens = tokens[:max_seq_len]
                mask = mask[:max_seq_len]
            if not any(mask):
                continue
            examples.append(
                {
                    "problem_id": rec.get("problem_id", ""),
                    "tokens": tokens[:-1],
                    "targets": tokens[1:],
                    "weights": [float(m) for m in mask[1:]],
                }
            )
    return examples


def _patch_mamba_fast_path() -> None:
    nemotron_mod = None
    for name, mod in sys.modules.items():
        if "modeling_nemotron_h" in name and hasattr(mod, "is_fast_path_available"):
            nemotron_mod = mod
            break
    if nemotron_mod is None:
        raise RuntimeError("modeling_nemotron_h not importable; check transformers version")
    nemotron_mod.is_fast_path_available = True  # type: ignore[attr-defined]


def _add_lm_head_lora(model, lora_cfg) -> None:
    from peft.tuners.lora import Linear as LoraLinear

    _causal_lm = model
    while hasattr(_causal_lm, "model"):
        _causal_lm = _causal_lm.model
    lm_head = _causal_lm.lm_head
    if isinstance(lm_head, LoraLinear):
        return
    model.base_model._create_and_replace(
        lora_cfg,
        "default",
        target=lm_head,
        target_name="lm_head",
        parent=_causal_lm,
    )


def _patch_forward_cce(model) -> None:
    from cut_cross_entropy import linear_cross_entropy

    _base = model
    while hasattr(_base, "model"):
        _base = _base.model

    def _patched_causal_forward(
        input_ids=None, attention_mask=None, labels=None, **kwargs
    ):
        backbone_out = _base.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **{
                k: v
                for k, v in kwargs.items()
                if k in ("position_ids", "past_key_values", "use_cache")
            },
        )
        hidden_states = backbone_out[0]
        lm_head = _base.lm_head
        base_w = lm_head.base_layer.weight
        lora_A = lm_head.lora_A["default"].weight
        lora_B = lm_head.lora_B["default"].weight
        scaling = lm_head.scaling["default"]
        lm_weight = base_w + scaling * lora_B @ lora_A
        if labels is not None:
            per_token_ce = linear_cross_entropy(
                hidden_states, lm_weight, labels, reduction="none"
            )
            loss = per_token_ce.mean()
        else:
            per_token_ce = None
            loss = None
        model._cached_per_token_ce = per_token_ce  # type: ignore[attr-defined]
        return loss

    _base.forward = _patched_causal_forward  # type: ignore[method-assign]


def _moe_tie_helpers(model: torch.nn.Module, cfg: TrainConfig):
    moe_tied_params: list[torch.Tensor] = []
    if not cfg.moe_tie_weights:

        def _tie_grads() -> None:
            return

        return _tie_grads

    w1_proj_names = ("gate_up_proj", "up_proj", "gate_proj", ".w1.")
    w2_proj_names = ("down_proj", ".w2.")
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if ".experts." not in name or ".lora_" not in name:
            continue
        is_w1 = any(p in name for p in w1_proj_names)
        is_w2 = any(p in name for p in w2_proj_names)
        is_A = ".lora_A." in name
        is_B = ".lora_B." in name
        should_tie = (is_w1 and is_A) or (is_w2 and is_B)
        if not should_tie or param.dim() < 2 or param.shape[0] <= 1:
            continue
        moe_tied_params.append(param)

    def _tie_param_init() -> None:
        with torch.no_grad():
            for p in moe_tied_params:
                mean = p.data.mean(dim=0, keepdim=True)
                p.data.copy_(mean.expand_as(p.data))

    def _tie_grads() -> None:
        with torch.no_grad():
            for p in moe_tied_params:
                if p.grad is None:
                    continue
                grad_sum = p.grad.sum(dim=0, keepdim=True)
                p.grad.copy_(grad_sum.expand_as(p.grad))

    if moe_tied_params:
        _tie_param_init()
    return _tie_grads


def train_loop(
    model: torch.nn.Module,
    examples: list[dict[str, Any]],
    cfg: TrainConfig,
    device: torch.device,
) -> None:
    optimizer: torch.optim.AdamW | None = None
    indices = list(range(len(examples)))
    if cfg.shuffle_dataset:
        rng = random.Random(0)
        rng.shuffle(indices)

    max_steps = len(examples) // cfg.batch_size
    num_steps = min(cfg.num_steps, max_steps)

    step = 0
    _tie_grads = _moe_tie_helpers(model, cfg)

    for batch_start in range(0, len(indices), cfg.batch_size):
        if step >= num_steps:
            break
        batch_indices = indices[batch_start : batch_start + cfg.batch_size]
        batch = [examples[i] for i in batch_indices]
        if not batch:
            continue

        n = len(batch)
        n_accum = math.ceil(n / cfg.micro_batch_size)
        total_loss_sum = 0.0
        total_weight_sum = 0.0

        for mb_start in range(0, n, cfg.micro_batch_size):
            mb_end = min(mb_start + cfg.micro_batch_size, n)
            mb_toks = [batch[i]["tokens"] for i in range(mb_start, mb_end)]
            mb_tgts = [batch[i]["targets"] for i in range(mb_start, mb_end)]
            mb_wts = [batch[i]["weights"] for i in range(mb_start, mb_end)]

            n_micro = len(mb_toks)
            max_len = max(len(t) for t in mb_toks)

            padded_input = torch.zeros(n_micro, max_len, dtype=torch.long, device=device)
            padded_targets = torch.zeros(n_micro, max_len, dtype=torch.long, device=device)
            padded_weights = torch.zeros(n_micro, max_len, dtype=torch.float32, device=device)
            attention_mask = torch.zeros(n_micro, max_len, dtype=torch.long, device=device)
            for i in range(n_micro):
                seq_len = len(mb_toks[i])
                padded_input[i, :seq_len] = torch.tensor(mb_toks[i], dtype=torch.long)
                padded_targets[i, :seq_len] = torch.tensor(mb_tgts[i], dtype=torch.long)
                padded_weights[i, :seq_len] = torch.tensor(mb_wts[i], dtype=torch.float32)
                attention_mask[i, :seq_len] = 1

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                model(
                    input_ids=padded_input,
                    attention_mask=attention_mask,
                    labels=padded_targets,
                    use_cache=False,
                )
                per_token_ce = model._cached_per_token_ce  # type: ignore[attr-defined]
                weighted_loss = per_token_ce * padded_weights
                weight_sum_t = padded_weights.sum()
                loss_sum_t = weighted_loss.sum()
                loss = loss_sum_t / weight_sum_t if weight_sum_t > 0 else loss_sum_t * 0.0

            (loss / n_accum).backward()
            total_loss_sum += loss_sum_t.item()
            total_weight_sum += weight_sum_t.item()
            del loss, per_token_ce, weighted_loss

        if optimizer is None:
            optimizer = torch.optim.AdamW(
                [p for p in model.parameters() if p.requires_grad],
                lr=cfg.learning_rate,
                betas=(0.9, 0.95),
                eps=1e-8,
                weight_decay=0.0,
            )

        lr = cfg.learning_rate * (1 - step / max(num_steps, 1))
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        _tie_grads()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], max_norm=1e9
        )
        optimizer.step()
        optimizer.zero_grad()

        loss_mean = total_loss_sum / total_weight_sum if total_weight_sum > 0 else 0.0
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        print(
            f"step {step + 1}/{num_steps} loss={loss_mean:.6f} lr={lr:.2e} peak_GB={peak_gb:.2f}",
            flush=True,
        )
        step += 1


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", required=True, help="HF local folder or hub id")
    p.add_argument("--corpus-jsonl", required=True)
    p.add_argument("--output-dir", default="./adapter_out")
    p.add_argument("--max-seq-len", type=int, default=4096)
    p.add_argument("--num-steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--micro-batch-size", type=int, default=1)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument(
        "--bf16-base",
        action="store_true",
        help="Match Kaggle: bf16 base weights (needs ~96 GB class VRAM per replica).",
    )
    p.add_argument("--no-moe-tie", action="store_true")
    args = p.parse_args()

    load_4bit = not args.bf16_base

    cfg = TrainConfig(
        max_seq_len=args.max_seq_len,
        num_steps=args.num_steps,
        batch_size=args.batch_size,
        micro_batch_size=args.micro_batch_size,
        learning_rate=args.lr,
        moe_tie_weights=not args.no_moe_tie,
    )

    examples = _load_examples_from_jsonl(args.corpus_jsonl, cfg.max_seq_len)
    print(f"Loaded {len(examples)} examples from {args.corpus_jsonl}")

    from unsloth import FastLanguageModel
    from peft import LoraConfig

    device_index = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device(f"cuda:{device_index}")

    model, _tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model_path,
        max_seq_length=cfg.max_seq_len,
        load_in_4bit=load_4bit,
        load_in_8bit=False,
        full_finetuning=False,
        trust_remote_code=True,
        unsloth_force_compile=True,
        attn_implementation="eager",
        dtype=torch.bfloat16,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=cfg.lora_rank,
        target_modules=TARGET_MODULES,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )
    FastLanguageModel.for_training(model)

    _patch_mamba_fast_path()
    _add_lm_head_lora(model, LoraConfig(r=cfg.lora_rank, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout))
    _patch_forward_cce(model)

    for name, param in model.named_parameters():
        if ".lora_" in name:
            param.data = param.data.to(torch.float32)

    # DDP: Unsloth docs recommend `torchrun` + one full replica per GPU. This script
    # patches inner forwards; wrap with DistributedDataParallel only after you verify
    # `model(...)` still hits the CCE path and that `model._cached_per_token_ce` is visible.

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable {trainable:,} / total {total:,}")

    train_loop(model, examples, cfg, device)

    os.makedirs(args.output_dir, exist_ok=True)
    model.save_pretrained(args.output_dir)
    # Match notebook: submission expects backbone.lm_head keys in adapter_model.safetensors
    from safetensors.torch import load_file, save_file

    st_path = os.path.join(args.output_dir, "adapter_model.safetensors")
    if os.path.isfile(st_path):
        tensors = load_file(st_path)
        renamed = {
            k.replace("base_model.model.lm_head.", "base_model.model.backbone.lm_head."): v
            for k, v in tensors.items()
        }
        save_file(renamed, st_path)
    print(f"Saved adapter to {args.output_dir}")


if __name__ == "__main__":
    main()
