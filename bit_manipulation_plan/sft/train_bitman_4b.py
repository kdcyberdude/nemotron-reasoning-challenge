"""Fine-tune nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 with LoRA on bit_manipulation CoT traces.

Inputs (one or more JSONL files concatenated):
- huikang_cot_corpus.jsonl  — fields: id, prompt, answer, huikang_trace, trace_valid, in_held_out, in_failures
- per_bit_corpus.jsonl      — fields: id, prompt, answer, huikang_trace, trace_valid, mode

Filtering:
- Use only rows where trace_valid == True (boxed answer matches ground truth).
- Drop rows where in_held_out == True (held-out leakage protection).
- Optional: --include-failures to add the 87 failure-set rows that DO have valid huikang traces.

Each training example formats via the Kaggle chat-template protocol:
- user      = prompt + "\nPlease put your final answer inside \\boxed{}. For example: \\boxed{your answer}"
- assistant = the huikang trace (already ends with \\boxed{<8-bit-binary>})

Loss is masked to assistant tokens only.

Nemotron-H quirks (per cipher_plan/sft):
- use_mamba_kernels=False at load
- LoRA targets exclude out_proj
- gradient_checkpointing_kwargs={"use_reentrant": False}
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

BOXED_SUFFIX = (
    "\nPlease put your final answer inside `\\boxed{}`. "
    "For example: `\\boxed{your answer}`"
)


def load_corpus(paths: list[Path], include_held_out: bool, include_failures: bool | None) -> list[dict]:
    """Load + filter rows from one or more JSONL files.

    - Drop rows with trace_valid != True.
    - Drop rows with in_held_out == True unless include_held_out.
    - If include_failures is True: include in_failures rows. If False: exclude them.
      If None (default): include them (they're valuable training signal).
    """
    rows: list[dict] = []
    for p in paths:
        for line in p.open():
            d = json.loads(line)
            if not d.get("trace_valid"):
                continue
            if not include_held_out and d.get("in_held_out"):
                continue
            if include_failures is False and d.get("in_failures"):
                continue
            trace = d.get("huikang_trace") or d.get("teacher_cot") or ""
            if not trace:
                continue
            rows.append({
                "id": d["id"],
                "prompt": d["prompt"],
                "trace": trace,
            })
    return rows


def build_dataset(rows: list[dict], tokenizer, max_seq: int):
    from datasets import Dataset

    def format_row(r: dict) -> dict:
        user_text = r["prompt"] + BOXED_SUFFIX
        messages = [{"role": "user", "content": user_text}]
        prompt_prefix = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        full_text = prompt_prefix + r["trace"] + (tokenizer.eos_token or "")
        full_ids = tokenizer(
            full_text, truncation=True, max_length=max_seq, add_special_tokens=False
        )["input_ids"]
        prefix_ids = tokenizer(
            prompt_prefix, truncation=True, max_length=max_seq, add_special_tokens=False
        )["input_ids"]
        # Mask loss on prefix
        n_prefix = min(len(prefix_ids), len(full_ids))
        labels = [-100] * n_prefix
        labels += full_ids[n_prefix:]
        return {
            "input_ids": full_ids,
            "labels": labels,
            "attention_mask": [1] * len(full_ids),
        }

    return Dataset.from_list([format_row(r) for r in rows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--corpus",
        type=Path,
        nargs="+",
        required=True,
        help="One or more JSONL paths to concatenate. Filters: trace_valid==True only.",
    )
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--gpu-id", type=int, default=-1)
    ap.add_argument("--model", default="nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16")
    ap.add_argument("--max-seq", type=int, default=8192)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument(
        "--include-failures",
        action="store_true",
        help="Include rows from the 196 model-failure set (default: included; pass --exclude-failures to drop).",
    )
    ap.add_argument(
        "--exclude-failures",
        action="store_true",
        help="Drop failure-set rows entirely.",
    )
    ap.add_argument(
        "--include-held-out",
        action="store_true",
        help="DANGER: include held_out_real rows in training. Default: excluded.",
    )
    ap.add_argument(
        "--target-modules",
        default="",
        help="Comma-separated LoRA target modules. Default: huikang's recipe (includes Mamba in_proj/out_proj + lm_head). Pass to override.",
    )
    ap.add_argument(
        "--save-merged",
        action="store_true",
        help="After saving the adapter, also merge LoRA into base and save merged model (sidesteps vLLM LoRA issues at inference).",
    )
    ap.add_argument(
        "--optim",
        default="adamw_torch",
        help="Optimizer. paged_adamw_8bit saves ~50% memory vs adamw_torch (requires bitsandbytes).",
    )
    args = ap.parse_args()

    if args.gpu_id >= 0:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu_id))
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForLanguageModeling,
        Trainer,
        TrainingArguments,
    )

    print(f"Model: {args.model}")
    print(f"GPU: CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'all')}")
    print(f"LoRA r={args.rank} α={args.alpha}  max_seq={args.max_seq}  epochs={args.epochs}  lr={args.lr}")

    include_failures: bool | None = None
    if args.exclude_failures:
        include_failures = False
    elif args.include_failures:
        include_failures = True

    rows = load_corpus(args.corpus, include_held_out=args.include_held_out, include_failures=include_failures)
    print(f"Loaded {len(rows)} valid traces from {len(args.corpus)} file(s)")
    # Quick corpus stats
    failures_in = sum(1 for r in rows if "in_failures" in r)
    print(f"  (held_out leakage check: 0 expected unless --include-held-out)")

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
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Huikang's target_modules for Nemotron-H — covers Mamba SSM layers (in_proj, out_proj)
    # which are 23 of 29 layers. lm_head included per huikang. gate_proj NOT in huikang's set.
    # Requires use_mamba_kernels=False (already set above) so out_proj LoRA-wrap is safe.
    target_modules = args.target_modules.split(",") if args.target_modules else [
        "k_proj", "o_proj", "in_proj", "q_proj", "up_proj", "v_proj", "down_proj", "out_proj", "lm_head",
    ]
    print(f"  target_modules: {target_modules}")
    lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=args.dropout,
        bias="none",
        target_modules=target_modules,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Coverage assertion — catches the JOB-200 bug class (Mamba layers frozen).
    # Count actual LoRA-wrapped modules vs the model's total nn.Linear-equivalent layers.
    try:
        from peft.tuners.lora import Linear as LoraLinear
        n_lora_wrapped = sum(1 for _ in model.modules() if isinstance(_, LoraLinear))
        trainable_pct = 100 * sum(p.numel() for p in model.parameters() if p.requires_grad) / sum(p.numel() for p in model.parameters())
        if trainable_pct < 0.7:
            print(
                f"WARNING: only {trainable_pct:.2f}% of parameters are trainable. "
                "JOB-200 saw 0.51% (Mamba layers frozen) and produced a broken adapter. "
                "Verify target_modules covers in_proj/out_proj/lm_head for Nemotron-H."
            )
        print(f"  LoRA-wrapped modules: {n_lora_wrapped}")
    except Exception as e:
        print(f"  (skip coverage assertion: {e})")

    train_ds = build_dataset(rows, tokenizer, args.max_seq)
    print(f"Built training dataset with {len(train_ds)} examples; first seq len: {len(train_ds[0]['input_ids'])}")

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        logging_steps=1,
        save_strategy="epoch",
        save_total_limit=1,
        bf16=True,
        gradient_checkpointing=True,
        report_to=[],
        remove_unused_columns=False,
        optim=args.optim,
    )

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

    if args.save_merged:
        merged_out = args.output_dir / "merged"
        print(f"Merging LoRA into base and saving to: {merged_out}")
        merged = model.merge_and_unload()
        merged.save_pretrained(str(merged_out))
        tokenizer.save_pretrained(str(merged_out))
        print(f"Saved merged model to: {merged_out}")


if __name__ == "__main__":
    main()
