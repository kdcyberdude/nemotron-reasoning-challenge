"""Fine-tune nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 with LoRA on cipher CoT traces.

Inputs:
  - --corpus: JSONL with {id, prompt, teacher_cot, answer, correct, ...}
              filter is built-in: we use only correct==True rows
  - --output-dir: where to save the LoRA adapter
  - --gpu-id:   CUDA device id (passed via CUDA_VISIBLE_DEVICES)
  - --max-seq:  default 8192 (matches Kaggle inference budget)
  - --rank:     LoRA r (default 32, the submission cap)
  - --alpha:    LoRA α (default 64 = 2r)
  - --epochs:   default 3
  - --lr:       default 5e-4 (per existing HP search recommendation)

Each training example is formatted using the same Kaggle protocol so the
adapter learns to emit CoT in exactly the form Kaggle scores:

  user message    = original prompt + "\nPlease put your final answer
                    inside \boxed{}. For example: \boxed{your answer}"
  assistant text  = the teacher CoT trace (which already ends with \boxed{...})

apply_chat_template(messages, add_generation_prompt=False, enable_thinking=True)
produces a single training string. We compute loss only on the assistant tokens.

Per Task 10 (GRPO compatibility doc), Nemotron-H needs:
  - use_mamba_kernels=False at load
  - exclude out_proj from LoRA targets
  - gradient_checkpointing_kwargs={"use_reentrant": False}
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


BOXED_SUFFIX = "\nPlease put your final answer inside \\boxed{}. For example: \\boxed{your answer}"


def load_correct_traces(path: Path) -> list[dict]:
    rows = []
    with path.open() as f:
        for line in f:
            d = json.loads(line)
            if not d.get("correct"):
                continue
            if not d.get("teacher_cot"):
                continue
            rows.append({"prompt": d["prompt"], "teacher_cot": d["teacher_cot"]})
    return rows


def build_dataset(rows: list[dict], tokenizer, max_seq: int):
    """Format rows into training examples with the Kaggle chat template.

    Returns a HF datasets.Dataset with `input_ids` and `labels` (loss only on
    assistant tokens).
    """
    from datasets import Dataset

    def format_row(r: dict) -> dict:
        user_text = r["prompt"] + BOXED_SUFFIX
        messages = [{"role": "user", "content": user_text}]
        # Render the prompt prefix (everything up to but not including the assistant turn)
        prompt_prefix = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        # Full text = prompt_prefix + assistant CoT + EOS
        full_text = prompt_prefix + r["teacher_cot"] + (tokenizer.eos_token or "")
        # Tokenize both
        full_ids = tokenizer(full_text, truncation=True, max_length=max_seq, add_special_tokens=False)["input_ids"]
        prefix_ids = tokenizer(prompt_prefix, truncation=True, max_length=max_seq, add_special_tokens=False)["input_ids"]
        # Loss mask: -100 over prefix tokens, real labels over assistant tokens
        labels = [-100] * min(len(prefix_ids), len(full_ids))
        labels += full_ids[len(prefix_ids):]
        return {"input_ids": full_ids, "labels": labels, "attention_mask": [1] * len(full_ids)}

    return Dataset.from_list([format_row(r) for r in rows])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--gpu-id", type=int, default=-1, help="CUDA device id; -1 to inherit env")
    ap.add_argument("--model", default="nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16")
    ap.add_argument("--max-seq", type=int, default=2048)        # was 8192; our determ traces are ~1300 tok max
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=2)        # was 3 — too aggressive on 38 examples
    ap.add_argument("--lr", type=float, default=2e-4)       # was 5e-4 — caused grad blowups
    ap.add_argument("--batch-size", type=int, default=4)        # was 1; 4090 has 24GB, our seqs are ~1300 tok
    ap.add_argument("--grad-accum", type=int, default=2)        # was 8; keeps effective batch = 8
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--max-steps", type=int, default=-1, help="Override num_train_epochs; -1 = use epochs")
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
    )
    from peft import LoraConfig, get_peft_model

    # Custom collator that PRESERVES the labels we computed (HF's default
    # DataCollatorForLanguageModeling(mlm=False) overwrites labels with
    # input_ids.clone(), which trains the model on the prompt prefix too.)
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
    print(f"GPU: CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'all')}")
    print(f"LoRA r={args.rank} α={args.alpha}  max_seq={args.max_seq}  epochs={args.epochs}  lr={args.lr}")

    rows = load_correct_traces(args.corpus)
    print(f"Loaded {len(rows)} correct teacher traces from {args.corpus}")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map={"": 0},
        # Nemotron-H specific: disable Mamba kernels to avoid meta-tensor / ZeRO issues
        use_mamba_kernels=False,
    )
    model.config.use_cache = False
    # gradient_checkpointing was needed for 4B at seq=8192 batch=1; with seq=2048 batch=4
    # we have ~12 GB activations which fits in 24 GB GPU — turn it off for speed.
    # Re-enable with --max-seq 8192 or batch_size > 4 if OOMs occur.

    # Per Task 10 docs: target attention QKV + O + MLP, EXCLUDE out_proj
    # (Mamba's out_proj is read as raw pointer by its CUDA kernel; LoRA wrap breaks it.)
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

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,  # overrides epochs when > 0
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        max_grad_norm=1.0,                # NEW: gradient clipping (prev run hit grad_norm=338 → blew up LoRA)
        logging_steps=1,
        save_strategy="epoch",
        save_total_limit=1,
        bf16=True,
        gradient_checkpointing=True,         # needed for seq > 4096 or batch < 4 on 4090
        gradient_checkpointing_kwargs={"use_reentrant": False},  # required for Mamba-H
        report_to=[],
        remove_unused_columns=False,
        optim="adamw_torch",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        data_collator=collator,
    )
    trainer.train()

    # Save the final adapter
    adapter_out = args.output_dir / "adapter"
    model.save_pretrained(str(adapter_out))
    tokenizer.save_pretrained(str(adapter_out))
    print(f"Saved adapter to: {adapter_out}")


if __name__ == "__main__":
    main()
