#!/usr/bin/env python3
"""
Feasibility test: Nemotron-H 30B-A3B on a single RTX 4090 (24 GB).

Optimizations to fit 30B into 24 GB:
  - 4-bit NF4 QLoRA (base weights ~15 GB)
  - LoRA rank=16 (minimum), targets attention + MLP gate/up/down
  - Gradient checkpointing = "unsloth" (recompute instead of storing activations)
  - Batch size 1, GA=4 for effective batch 4
  - Max seq = 8000 (constraint)
  - CCE (cut_cross_entropy) for memory-efficient loss
  - Eager attention (no flash-attn — 4090 supports it but GC + flash-attn
    has interaction issues with some models; fallback to eager is safer)

Usage:
  CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 \
  .venv/bin/python scripts/sft_30b_single_4090.py [--max-steps 20]
"""

import argparse
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).parent.parent


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--max-steps", type=int, default=20,
                    help="Steps to run (default 20 for feasibility check)")
    ap.add_argument("--output-dir", default=str(ROOT / "runs" / "sft-30b-4090"))
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-seq", type=int, default=8000)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--full-run", action="store_true",
                    help="Run all available examples (not just feasibility check)")
    return ap.parse_args()


def main():
    args = parse_args()

    model_path = args.model_path
    if model_path is None:
        candidates = sorted((ROOT / "models").glob("*Nemotron*30B*BF16*"))
        if not candidates:
            candidates = sorted((ROOT / "models").glob("*Nemotron*30B*"))
        assert candidates, "No 30B Nemotron model found under models/"
        model_path = str(candidates[0])
    print(f"Model: {model_path}", flush=True)
    print(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', 'all')}", flush=True)
    print(f"rank={args.rank}  max_seq={args.max_seq}  max_steps={args.max_steps}", flush=True)

    # ── Imports (after env is set) ─────────────────────────────────────────────
    from unsloth import FastLanguageModel

    # ── CUDA allocator: reduce fragmentation ──────────────────────────────────
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    # ── Load model in 4-bit — force all to GPU ────────────────────────────────
    # device_map="auto" uses BF16 sizes (~60 GB) for placement decisions, so it
    # ALWAYS spills some layers to CPU even though the NF4 model fits in 21 GiB.
    # Spilled layers become meta tensors → dispatch-hook/autograd conflict in backward.
    # Fix: device_map={"":"cuda:0"} forces all layers to GPU. Unsloth's loader
    # processes shards incrementally (load shard in BF16, quantize to NF4, free BF16),
    # so peak VRAM ≈ 21 GiB NF4 + 1 GiB BF16 shard = 22 GiB < 23.52 GiB.
    print("\nLoading model in 4-bit NF4 (forced all-GPU) ...", flush=True)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path,
        max_seq_length=args.max_seq,
        load_in_4bit=True,
        load_in_8bit=False,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        trust_remote_code=True,
        attn_implementation="eager",
    )
    vram_after_load = torch.cuda.memory_allocated() / 1e9
    print(f"VRAM after load: {vram_after_load:.2f} GB", flush=True)

    # ── Apply LoRA ─────────────────────────────────────────────────────────────
    # Attention-only targets: Unsloth's MoE auto-detection triggers on up_proj/
    # down_proj and adds 434M expert LoRA params (~0.9 GiB). Omitting those keeps
    # the adapter to ~18 MB and leaves 2+ GiB for activations + optimizer.
    # GC="unsloth": fast Unsloth recompute; safe here because no meta tensors.
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.rank,
        lora_alpha=args.rank * 2,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"LoRA applied: {trainable:,} / {total:,} trainable params", flush=True)
    print(f"VRAM after LoRA: {torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    # ── Dataset ────────────────────────────────────────────────────────────────
    # SFTTrainer fails with CPU-offloaded meta tensors (Unsloth fix_untrained_tokens).
    # Use a simple training loop instead.
    import pandas as pd

    csv_path = ROOT / "dataset" / "train.csv"
    df = pd.read_csv(csv_path)
    n_samples = len(df) if args.full_run else min(200, len(df))
    df = df.head(n_samples)

    chat_template = (
        "<|im_start|>user\n{prompt}<|im_end|>\n"
        "<|im_start|>assistant\n{answer}<|im_end|>"
    )
    texts = [
        chat_template.format(prompt=str(r["prompt"]), answer=str(r["answer"]))
        for _, r in df.iterrows()
    ]
    print(f"Dataset: {len(texts)} examples", flush=True)

    # Tokenize upfront — cap at max_seq
    print("Tokenizing ...", flush=True)
    encoded = tokenizer(
        texts,
        max_length=args.max_seq,
        truncation=True,
        padding=False,
        return_tensors=None,
    )
    input_ids_list = encoded["input_ids"]
    print(f"Tokenized. Example length range: {min(len(x) for x in input_ids_list)}–{max(len(x) for x in input_ids_list)}", flush=True)

    # ── Simple training loop ────────────────────────────────────────────────────
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    FastLanguageModel.for_training(model)

    import bitsandbytes as bnb
    optimizer = bnb.optim.AdamW8bit(
        [p for p in model.parameters() if p.requires_grad],
        lr=2e-4, betas=(0.9, 0.95), eps=1e-8,
    )

    # Determine the first GPU device (everything else may be on CPU)
    first_gpu = next(p.device for p in model.parameters() if p.device.type == "cuda")
    print(f"Primary compute device: {first_gpu}", flush=True)

    torch.cuda.reset_peak_memory_stats()
    print(f"\nPeak VRAM before training: {torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)
    print(f"\n{'='*50}")
    print(f"Starting training: {args.max_steps} steps, seq={args.max_seq}, rank={args.rank}")
    print(f"{'='*50}\n", flush=True)

    model.train()
    step = 0
    accum = 0
    loss_accum = 0.0
    optimizer.zero_grad()

    import random
    random.shuffle(input_ids_list)

    for ids in input_ids_list:
        if step >= args.max_steps:
            break

        ids_t = torch.tensor([ids], dtype=torch.long, device=first_gpu)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_m = model(input_ids=ids_t, labels=ids_t, use_cache=False)
            loss = out_m.loss / args.grad_accum

        loss.backward()
        loss_accum += loss.item()
        accum += 1

        if accum == args.grad_accum:
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0
            )
            optimizer.step()
            optimizer.zero_grad()
            step += 1
            peak_gb = torch.cuda.max_memory_allocated() / 1e9
            print(f"  step {step}/{args.max_steps}: loss={loss_accum:.4f}  peak_GB={peak_gb:.2f}", flush=True)
            loss_accum = 0.0
            accum = 0

    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    print(f"\n{'='*50}", flush=True)
    print(f"Training complete!", flush=True)
    print(f"Peak VRAM during training: {peak_gb:.2f} GB", flush=True)
    print(f"FEASIBLE on RTX 4090 (24 GB): {'YES' if peak_gb < 24 else 'NO — OOM'}", flush=True)
    print(f"{'='*50}", flush=True)

    model.save_pretrained(str(out / "adapter"))
    print(f"Adapter saved to {out}/adapter", flush=True)


if __name__ == "__main__":
    main()
