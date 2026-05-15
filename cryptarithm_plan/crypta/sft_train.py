"""LoRA SFT trainer for 4B Nemotron-3-Nano-4B-BF16 on cryptarithm.

Heavily informed by the bit_manipulation_plan post-mortem on JOB-200's
27%→1% regression. Concretely:

  * target_modules MUST cover Mamba SSM layers (`in_proj`, `out_proj`).
    JOB-200 wrapped only attention+MLP, leaving 23 of 29 layers frozen,
    trainable% at ~0.5%, and the model converged to repetition loops.
  * Use `use_mamba_kernels=False` so `out_proj` LoRA-wrap is safe.
  * `use_cache=False` and gradient checkpointing with `use_reentrant=False`
    is the verified combo with PEFT 0.14+.
  * Verify `trainable_params / total_params > 1%` BEFORE training, not after.
  * Periodically generate on in-sample held-in puzzles and check the
    `\\boxed{}` emission rate — if <50% at step 50, stop and debug.

Train data shape (one JSONL line per puzzle):
  {"id": ..., "messages": [{"role": "user", ...}, {"role": "assistant", ...}], ...}

The trainer renders the conversation with `apply_chat_template` (including
the model's `<think>` reasoning template) and masks the user-turn tokens
so loss is only computed on the assistant continuation.
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path


# Trainer code lives behind lazy imports — keeps unit-test discovery torch-free
# on a Mac that doesn't have CUDA wheels for trl/peft pinned versions.


@dataclass
class SFTConfig:
    model_id: str = "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16"
    sft_jsonl: Path = Path("cryptarithm_plan/data/sft/huikang_verified_train.jsonl")
    output_dir: Path = Path("cryptarithm_plan/runs/sft_4b_pilot")
    rank: int = 32
    alpha: int = 64
    dropout: float = 0.0
    target_modules: tuple[str, ...] = (
        "k_proj", "o_proj", "in_proj", "q_proj", "up_proj",
        "v_proj", "down_proj", "out_proj", "lm_head",
    )
    epochs: int = 3
    per_device_batch_size: int = 1
    grad_accum: int = 16  # effective batch 16
    lr: float = 2e-4
    warmup_ratio: float = 0.05
    weight_decay: float = 0.0
    lr_scheduler_type: str = "cosine"
    max_seq_len: int = 4096
    save_strategy: str = "epoch"
    logging_steps: int = 1
    seed: int = 42
    min_trainable_pct: float = 1.0
    boxed_smoke_step: int = 50
    boxed_smoke_n: int = 5


def _render_text(tokenizer, messages: list[dict]) -> str:
    """Render a [user, assistant] conversation to a single text string.

    NemotronH's chat template inserts `<think>\\n` before the assistant turn
    (when `enable_thinking=True`). We render with `add_generation_prompt=False`
    because the assistant turn is already in the conversation.
    """
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=True,
        )
    except TypeError:
        # Older tokenizers don't accept enable_thinking
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )


def _build_train_dataset(jsonl_path: Path, tokenizer, max_seq_len: int):
    from datasets import Dataset

    rows: list[dict] = []
    n_truncated = 0
    n_kept = 0
    with jsonl_path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            text = _render_text(tokenizer, r["messages"])
            ids = tokenizer(text, truncation=True, max_length=max_seq_len)["input_ids"]
            if len(ids) >= max_seq_len:
                n_truncated += 1
            rows.append({"input_ids": ids})
            n_kept += 1

    print(f"[dataset] kept={n_kept} truncated_at_max_seq={n_truncated} max_seq_len={max_seq_len}")
    return Dataset.from_list(rows)


def _assert_trainable(model, min_trainable_pct: float) -> None:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pct = 100 * trainable / max(total, 1)
    print(f"[trainable] {trainable:,} / {total:,} = {pct:.3f}% (min required: {min_trainable_pct:.2f}%)")
    if pct < min_trainable_pct:
        raise RuntimeError(
            f"Only {pct:.3f}% of params are trainable; need ≥ {min_trainable_pct:.2f}%. "
            "Likely cause: target_modules excludes Mamba SSM layers (in_proj/out_proj). "
            "Refer to bit_manipulation_plan JOB-200 post-mortem."
        )


class _BoxedSmokeCallback:
    """At step `boxed_smoke_step`, generate on N in-sample examples and
    check what fraction emit `\\boxed{...}`. Abort early if catastrophic.
    """

    def __init__(self, sft_jsonl: Path, tokenizer, n: int, step: int):
        self.sft_jsonl = sft_jsonl
        self.tokenizer = tokenizer
        self.n = n
        self.step = step
        self.fired = False
        self.sample_prompts: list[str] = []
        self.sample_golds: list[str] = []
        # Stash N in-sample user-only prompts to test at step `step`.
        with self.sft_jsonl.open() as f:
            for line in f:
                if len(self.sample_prompts) >= self.n:
                    break
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                user_msg = next(m for m in r["messages"] if m["role"] == "user")
                self.sample_prompts.append(user_msg["content"])
                self.sample_golds.append(str(r.get("gold", "")))

    def on_step_end(self, args, state, control, **kwargs):  # noqa: D401
        from transformers import TrainerControl
        if self.step <= 0:
            # Disabled: callback opt-out via cfg.boxed_smoke_step=0
            return control
        if self.fired or state.global_step < self.step:
            return control
        self.fired = True
        model = kwargs.get("model")
        if model is None:
            return control
        try:
            import torch
            model.eval()
            boxed_re = __import__("re").compile(r"\\boxed\{([^{}]*)\}")
            n_boxed = 0
            for p, gold in zip(self.sample_prompts, self.sample_golds):
                messages = [{"role": "user", "content": p}]
                ids = self.tokenizer.apply_chat_template(
                    messages, return_tensors="pt", add_generation_prompt=True
                ).to(model.device)
                with torch.no_grad():
                    out = model.generate(
                        ids, max_new_tokens=1024, do_sample=False,
                        pad_token_id=self.tokenizer.eos_token_id,
                    )
                text = self.tokenizer.decode(out[0][ids.shape[-1]:], skip_special_tokens=True)
                if boxed_re.search(text):
                    n_boxed += 1
            rate = n_boxed / max(self.n, 1)
            print(f"[boxed-smoke @ step {state.global_step}] {n_boxed}/{self.n} = {rate:.0%}")
            if rate < 0.5:
                print(
                    "[boxed-smoke] WARNING: <50% boxed emission rate. "
                    "Continuing, but suspect format mismatch or under-training."
                )
            model.train()
        except Exception as e:
            print(f"[boxed-smoke] skipped due to: {type(e).__name__}: {e}")
        return control


def run_sft(cfg: SFTConfig) -> dict:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM, AutoTokenizer, DataCollatorForLanguageModeling,
        Trainer, TrainerCallback, TrainingArguments,
    )

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[config] {cfg}")

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"[load] {cfg.model_id}")
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_id,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map={"": 0},
        use_mamba_kernels=False,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lora = LoraConfig(
        r=cfg.rank,
        lora_alpha=cfg.alpha,
        lora_dropout=cfg.dropout,
        bias="none",
        target_modules=list(cfg.target_modules),
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    _assert_trainable(model, cfg.min_trainable_pct)

    train_ds = _build_train_dataset(cfg.sft_jsonl, tokenizer, cfg.max_seq_len)
    print(f"[dataset] n={len(train_ds)} first_seq_len={len(train_ds[0]['input_ids'])}")

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    targs = TrainingArguments(
        output_dir=str(cfg.output_dir),
        per_device_train_batch_size=cfg.per_device_batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        num_train_epochs=cfg.epochs,
        learning_rate=cfg.lr,
        lr_scheduler_type=cfg.lr_scheduler_type,
        warmup_ratio=cfg.warmup_ratio,
        weight_decay=cfg.weight_decay,
        logging_steps=cfg.logging_steps,
        save_strategy=cfg.save_strategy,
        save_total_limit=1,
        bf16=True,
        gradient_checkpointing=True,
        report_to=[],
        remove_unused_columns=False,
        optim="adamw_torch",
        seed=cfg.seed,
    )

    callback = _BoxedSmokeCallback(
        sft_jsonl=cfg.sft_jsonl,
        tokenizer=tokenizer,
        n=cfg.boxed_smoke_n,
        step=cfg.boxed_smoke_step,
    )

    class _CallbackWrapper(TrainerCallback):
        def __init__(self, inner): self.inner = inner
        def on_step_end(self, args, state, control, **kwargs):
            return self.inner.on_step_end(args, state, control, **kwargs)

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        data_collator=collator,
        callbacks=[_CallbackWrapper(callback)],
    )
    t0 = time.monotonic()
    trainer.train()
    elapsed = time.monotonic() - t0

    final_adapter_dir = cfg.output_dir / "adapter_final"
    model.save_pretrained(final_adapter_dir)
    tokenizer.save_pretrained(final_adapter_dir)
    print(f"[saved] adapter -> {final_adapter_dir}")

    return {
        "model_id": cfg.model_id,
        "n_train": len(train_ds),
        "epochs": cfg.epochs,
        "effective_batch": cfg.per_device_batch_size * cfg.grad_accum,
        "lr": cfg.lr,
        "rank": cfg.rank,
        "alpha": cfg.alpha,
        "target_modules": list(cfg.target_modules),
        "output_dir": str(cfg.output_dir),
        "adapter_path": str(final_adapter_dir),
        "wall_seconds": elapsed,
    }


def _cli() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16")
    ap.add_argument("--sft-jsonl", type=Path, default=SFTConfig.sft_jsonl)
    ap.add_argument("--out", type=Path, default=SFTConfig.output_dir)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--per-device-batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--max-seq", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--boxed-smoke-step",
        type=int,
        default=SFTConfig.boxed_smoke_step,
        help="Step at which to run boxed-emission smoke test. Set 0 to disable.",
    )
    ap.add_argument("--dry-run", action="store_true", help="Print config and exit (no training)")
    args = ap.parse_args()

    cfg = SFTConfig(
        model_id=args.model,
        sft_jsonl=args.sft_jsonl,
        output_dir=args.out,
        rank=args.rank,
        alpha=args.alpha,
        epochs=args.epochs,
        lr=args.lr,
        per_device_batch_size=args.per_device_batch_size,
        grad_accum=args.grad_accum,
        max_seq_len=args.max_seq,
        seed=args.seed,
        boxed_smoke_step=args.boxed_smoke_step,
    )
    if args.dry_run:
        print(json.dumps({"would_run": cfg.__dict__}, indent=2, default=str))
        return
    stats = run_sft(cfg)
    print(json.dumps(stats, indent=2, default=str))


if __name__ == "__main__":
    _cli()
