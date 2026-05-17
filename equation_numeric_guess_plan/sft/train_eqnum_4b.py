"""Fine-tune nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 with LoRA on equation_numeric synth puzzles.

Reads our synth JSONL (`{id, prompt, answer, subtype, operator_family, ...}`)
and trains LoRA to emit `\\boxed{answer}` given the puzzle prompt.

This is the answer-only variant (no CoT trace). For a CoT-aware variant, swap
the target string in build_dataset.

Nemotron-H quirks handled:
- `use_mamba_kernels=False` at load (avoids meta-tensor issues)
- LoRA targets EXCLUDE `out_proj` (Mamba SSM kernel reads weight as raw pointer)
- `gradient_checkpointing_kwargs={"use_reentrant": False}`
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


_BOXED_SUFFIX = "\nPlease put your final answer inside \\boxed{}. For example: \\boxed{your answer}"


def load_corpus(path: Path) -> list[dict]:
    """Load JSONL; return list of {prompt, answer, ?reasoning} dicts."""
    rows: list[dict] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if "prompt" not in d or "answer" not in d:
                continue
            row: dict = {"prompt": d["prompt"], "answer": str(d["answer"])}
            if d.get("reasoning"):
                row["reasoning"] = d["reasoning"]
            rows.append(row)
    return rows


def build_dataset(rows: list[dict], tokenizer, max_seq: int):
    """Format rows into training examples with the Kaggle chat template.

    user content   = prompt + BOXED_SUFFIX
    assistant text = "\\boxed{<answer>}"
    Loss is computed only on the assistant tokens.
    """
    from datasets import Dataset

    def format_row(r: dict) -> dict:
        user_text = r["prompt"] + _BOXED_SUFFIX
        messages = [{"role": "user", "content": user_text}]
        prompt_prefix = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,    # no thinking — this is the answer-only variant
        )
        # If a CoT reasoning trace is present, use it; otherwise answer-only.
        if r.get("reasoning"):
            assistant_text = r["reasoning"]
        else:
            assistant_text = f"\\boxed{{{r['answer']}}}"
        full_text = prompt_prefix + assistant_text + (tokenizer.eos_token or "")
        full_ids = tokenizer(full_text, truncation=True, max_length=max_seq, add_special_tokens=False)["input_ids"]
        prefix_ids = tokenizer(prompt_prefix, truncation=True, max_length=max_seq, add_special_tokens=False)["input_ids"]
        labels = [-100] * min(len(prefix_ids), len(full_ids))
        labels += full_ids[len(prefix_ids):]
        return {"input_ids": full_ids, "labels": labels, "attention_mask": [1] * len(full_ids)}

    return Dataset.from_list([format_row(r) for r in rows])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, required=True, help="JSONL with id/prompt/answer rows")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--gpu-id", type=int, default=-1, help="CUDA device id; -1 to inherit env")
    ap.add_argument("--model", default="nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16")
    ap.add_argument("--max-seq", type=int, default=1024)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--warmup-steps", type=int, default=50)
    ap.add_argument("--warmup-ratio", type=float, default=0.0,
                    help="If > 0, use ratio-based warmup instead of warmup-steps")
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-rows", type=int, default=0,
                    help="If > 0, truncate corpus to this many rows (for subsetting).")
    args = ap.parse_args()

    if args.gpu_id >= 0:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu_id))
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
        set_seed,
    )
    from peft import LoraConfig, get_peft_model

    set_seed(args.seed)

    class CompletionOnlyCollator:
        def __init__(self, pad_token_id: int):
            self.pad_token_id = pad_token_id

        def __call__(self, features):
            max_len = max(len(f["input_ids"]) for f in features)
            input_ids, labels, attention_mask = [], [], []
            for f in features:
                ids = f["input_ids"]
                lbl = f["labels"]
                mask = f.get("attention_mask", [1] * len(ids))
                n_pad = max_len - len(ids)
                input_ids.append(ids + [self.pad_token_id] * n_pad)
                labels.append(lbl + [-100] * n_pad)
                attention_mask.append(mask + [0] * n_pad)
            return {
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
                "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            }

    print(f"Model: {args.model}")
    print(f"GPU: CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'all')} ORDER={os.environ.get('CUDA_DEVICE_ORDER', 'default')}")
    print(f"LoRA r={args.rank} α={args.alpha}  max_seq={args.max_seq}  epochs={args.epochs}  lr={args.lr}")

    rows = load_corpus(args.corpus)
    if args.max_rows > 0:
        rows = rows[:args.max_rows]
    print(f"Loaded {len(rows)} rows from {args.corpus}")
    if not rows:
        raise SystemExit("empty corpus")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map={"": 0},
        use_mamba_kernels=False,
    )
    model.config.use_cache = False

    lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=args.dropout,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    train_ds = build_dataset(rows, tokenizer, args.max_seq)
    print(f"Built training dataset with {len(train_ds)} examples; first seq len: {len(train_ds[0]['input_ids'])}")

    collator = CompletionOnlyCollator(pad_token_id=tokenizer.pad_token_id)

    training_args_kwargs = dict(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        weight_decay=args.weight_decay,
        max_grad_norm=1.0,
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=1,
        bf16=True,
        gradient_checkpointing=False,
        report_to=[],
        remove_unused_columns=False,
        optim="adamw_torch",
        seed=args.seed,
    )
    if args.warmup_ratio > 0:
        training_args_kwargs["warmup_ratio"] = args.warmup_ratio
    else:
        training_args_kwargs["warmup_steps"] = args.warmup_steps
    training_args = TrainingArguments(**training_args_kwargs)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        data_collator=collator,
    )
    trainer.train()

    adapter_out = args.output_dir / "adapter"
    model.save_pretrained(str(adapter_out))
    tokenizer.save_pretrained(str(adapter_out))
    print(f"Saved adapter to: {adapter_out}")


if __name__ == "__main__":
    main()
