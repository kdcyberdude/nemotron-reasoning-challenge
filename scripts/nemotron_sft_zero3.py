#!/usr/bin/env python3
"""
Nemotron-3-Nano-30B LoRA SFT with DeepSpeed ZeRO-3 via Accelerate + TRL SFTTrainer.
ZeRO-3 shards base model params across all 6 GPUs (~10.5 GB BF16 per GPU).
All GPUs run forward/backward simultaneously — true data parallelism, no serial pipeline.

CRITICAL gotchas vs device_map=sequential:
  1. use_mamba_kernels=False during load — ZeRO-3 init uses meta device; mamba-ssm kernels
     cannot run on meta tensors. Disable for load; mamba falls back to PyTorch reference impl.
  2. Exclude out_proj from LoRA targets — Mamba custom CUDA kernel reads out_proj.weight
     directly as a raw pointer. A LoRA wrapper around it causes wrong results or segfault.
  3. gradient_checkpointing with use_reentrant=False — reentrant variant confuses ZeRO-3
     hook-based param re-gather.
  4. All-rank save via zero3_save_16bit_model: true in accelerate config.

Launch (6 GPUs):
  export HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2,3,5,0,1,4
  accelerate launch --config_file scripts/configs/deepspeed_zero3_6gpu.yaml \\
    scripts/nemotron_sft_zero3.py \\
    --model-path /path/to/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 \\
    --corpus-jsonl /path/to/corpus.jsonl \\
    --output-dir ./runs/zero3_run_001

Launch (3x5090 only):
  export CUDA_VISIBLE_DEVICES=0,1,4
  accelerate launch --config_file scripts/configs/deepspeed_zero3_3gpu.yaml \\
    scripts/nemotron_sft_zero3.py ...
"""
import os
import argparse
import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTConfig, SFTTrainer
from datasets import Dataset


def load_jsonl(path: str, max_seq_len: int) -> Dataset:
    rows = []
    with open(path) as f:
        for line in f:
            rec = json.loads(line.strip())
            tokens = rec["tokens"][:max_seq_len]
            mask = rec.get("mask", [1] * len(tokens))[:max_seq_len]
            labels = [t if m else -100 for t, m in zip(tokens, mask)]
            rows.append({"input_ids": tokens[:-1], "labels": labels[1:]})
    return Dataset.from_list(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--corpus-jsonl", required=True)
    ap.add_argument("--output-dir", default="./runs/zero3_run")
    ap.add_argument("--max-seq-len", type=int, default=8192)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--grad-accum", type=int, default=4)
    args = ap.parse_args()

    # Do NOT pass device_map or low_cpu_mem_usage here — ZeRO-3's zero.Init handles placement.
    # use_mamba_kernels=False: mamba-ssm CUDA kernels require real (non-meta) tensors.
    # ZeRO-3 constructs on meta device, so the custom kernels would crash during init.
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation="eager",
        use_mamba_kernels=False,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Exclude out_proj from LoRA: Mamba layers use a custom CUDA scan kernel that reads
    # out_proj.weight directly as a raw pointer — a LoRA wrapper breaks this.
    # in_proj is fine (called in plain Python before the custom scan).
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        bias="none",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "up_proj", "down_proj", "gate_proj",
            "in_proj",
            # out_proj excluded: Mamba custom kernel reads weight directly as raw pointer
        ],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    dataset = load_jsonl(args.corpus_jsonl, args.max_seq_len)

    training_args = SFTConfig(
        output_dir=args.output_dir,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        max_steps=args.steps,
        learning_rate=args.lr,
        lr_scheduler_type="constant",
        bf16=True,
        logging_steps=10,
        save_steps=500,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},  # reentrant breaks ZeRO-3 hooks
        optim="adamw_torch",
        warmup_steps=2,
        max_length=args.max_seq_len,
        dataset_text_field=None,
        remove_unused_columns=False,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        train_dataset=dataset,
    )
    trainer.train()
    # With ZeRO-3: save triggers all-rank gather + bf16 consolidation.
    # Requires zero3_save_16bit_model: true in accelerate config.
    trainer.save_model()


if __name__ == "__main__":
    main()
