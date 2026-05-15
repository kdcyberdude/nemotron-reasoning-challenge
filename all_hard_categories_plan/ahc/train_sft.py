"""Nemotron-3-Nano-4B LoRA SFT trainer for AHC axes.

Mirrors the validated pattern from cipher_plan/sft/train_cipher_4b.py
(commit 1f963c0 "completion-only collator + grad-clip + lr=2e-4"), adapted
for multi-category prompt->answer data with no teacher CoT.

Key Nemotron-H requirements baked in:
  * use_mamba_kernels=False at load (avoid Mamba meta-tensor / ZeRO issues)
  * gradient_checkpointing with use_reentrant=False (PEFT compat)
  * o_proj is the attention output; we do NOT target Mamba's out_proj
  * max_grad_norm=1.0 (an unbounded grad_norm hit 338 in cipher_plan's prior
    runs and blew up the LoRA -- clipping is non-negotiable)
  * lr=2e-4 cosine + dropout=0.0 + weight_decay=0.0 + warmup_ratio=0.05
  * PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True at process start

Each training row is one (prompt, answer) example. We build the user
message as `prompt + BOXED_SUFFIX` (Kaggle's instruction to put the final
answer inside \\boxed{}), then the assistant text is just `\\boxed{answer}`
(no CoT -- those land in Group B/STaR axes). Loss is computed only on the
assistant tokens via the CompletionOnlyCollator (labels = -100 over the
prompt prefix; real ids over the assistant tail).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from dataclasses import dataclass, field, asdict
from pathlib import Path

import pandas as pd
import yaml


_LOG = logging.getLogger("ahc.train_sft")
_LOCKED_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

BOXED_SUFFIX = "\nPlease put your final answer inside \\boxed{}. For example: \\boxed{your answer}"


@dataclass
class LoRAConfig:
    r: int = 32
    alpha: int = 64
    dropout: float = 0.0
    target_modules: list[str] = field(default_factory=lambda: list(_LOCKED_TARGETS))


@dataclass
class TrainingConfig:
    num_train_epochs: int = 2
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.05
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    logging_steps: int = 10
    save_steps: int = 500
    seed: int = 42
    bf16: bool = True
    max_seq_length: int = 4096
    optim: str = "adamw_torch"
    gradient_checkpointing: bool = True


@dataclass
class Config:
    exp_id: str
    model: str
    data: Path
    output_dir: Path
    lora: LoRAConfig
    training: TrainingConfig


def load_config(path: Path) -> Config:
    raw = yaml.safe_load(Path(path).read_text())
    lora = LoRAConfig(**raw.get("lora", {}))
    training = TrainingConfig(**raw.get("training", {}))
    if lora.r > 32:
        _LOG.warning("LoRA rank=%d exceeds Kaggle cap of 32; submission cannot use this adapter.", lora.r)
    return Config(
        exp_id=raw["exp_id"],
        model=raw["model"],
        data=Path(raw["data"]),
        output_dir=Path(raw["output_dir"]),
        lora=lora,
        training=training,
    )


def format_row(row: dict) -> dict:
    """Render one row's user_text + assistant_text (no tokenization).

    If the row has a `completion` field (RAFT-style training data), use it as
    the assistant text directly — it should already include the suffix
    `Therefore, the final answer is \\boxed{...}` and any post-thinking content.
    Otherwise, fall back to synthesising `\\boxed{answer}` (A1-style direct
    training; preserved for backwards compatibility but discouraged because
    it destroys reasoning — see EXP-A1-all3).

    Tests rely on this surface; trainer uses it via _tokenize_with_mask().
    """
    user_text = row["prompt"] + BOXED_SUFFIX
    completion = row.get("completion")
    if completion:
        assistant_text = completion
    else:
        assistant_text = f"\\boxed{{{row['answer']}}}"
    return {"user_text": user_text, "assistant_text": assistant_text}


def load_rows(data_path: Path) -> list[dict]:
    """Load training rows from a parquet or jsonl file.

    Required columns: prompt, answer.
    Optional column: completion (RAFT-style full assistant text). When
    present, training uses the full completion instead of bare \\boxed{answer}.
    """
    if data_path.suffix == ".parquet":
        df = pd.read_parquet(data_path)
    elif data_path.suffix == ".jsonl":
        df = pd.read_json(data_path, lines=True)
    else:
        raise ValueError(f"unsupported data suffix: {data_path.suffix}")
    cols = ["prompt", "answer"]
    if "completion" in df.columns:
        cols.append("completion")
    sub = df[cols].copy()
    for c in cols:
        sub[c] = sub[c].astype(str)
    return sub.to_dict(orient="records")


def _tokenize_with_mask(rows: list[dict], tokenizer, max_seq: int):
    """Tokenize + apply -100 label mask over the prompt prefix.

    Returns a Hugging Face Dataset with input_ids / labels / attention_mask.
    Loss is computed only on the assistant text (and EOS).
    """
    from datasets import Dataset

    def fmt(r: dict) -> dict:
        f = format_row(r)
        messages = [{"role": "user", "content": f["user_text"]}]
        prompt_prefix = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        full_text = prompt_prefix + f["assistant_text"] + (tokenizer.eos_token or "")
        full_ids = tokenizer(
            full_text, truncation=True, max_length=max_seq, add_special_tokens=False
        )["input_ids"]
        prefix_ids = tokenizer(
            prompt_prefix, truncation=True, max_length=max_seq, add_special_tokens=False
        )["input_ids"]
        labels = [-100] * min(len(prefix_ids), len(full_ids))
        labels += full_ids[len(prefix_ids):]
        return {
            "input_ids": full_ids,
            "labels": labels,
            "attention_mask": [1] * len(full_ids),
        }

    return Dataset.from_list([fmt(r) for r in rows])


def train(cfg: Config) -> Path:
    """Run SFT training. Returns the adapter output directory."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    serializable = {
        "exp_id": cfg.exp_id,
        "model": cfg.model,
        "data": str(cfg.data),
        "output_dir": str(cfg.output_dir),
        "lora": asdict(cfg.lora),
        "training": asdict(cfg.training),
    }
    (cfg.output_dir / "config.yaml").write_text(yaml.safe_dump(serializable, sort_keys=False))

    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    tok = AutoTokenizer.from_pretrained(cfg.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model,
        torch_dtype=torch.bfloat16 if cfg.training.bf16 else torch.float32,
        trust_remote_code=True,
        device_map={"": 0},
        use_mamba_kernels=False,
    )
    model.config.use_cache = False
    if cfg.training.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    peft_cfg = LoraConfig(
        r=cfg.lora.r,
        lora_alpha=cfg.lora.alpha,
        lora_dropout=cfg.lora.dropout,
        bias="none",
        target_modules=cfg.lora.target_modules,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_cfg)
    model.print_trainable_parameters()

    rows = load_rows(cfg.data)
    _LOG.info("loaded %d training rows from %s", len(rows), cfg.data)
    train_ds = _tokenize_with_mask(rows, tok, cfg.training.max_seq_length)
    _LOG.info("tokenised: %d examples; first seq len = %d", len(train_ds), len(train_ds[0]["input_ids"]))

    class CompletionOnlyCollator:
        def __init__(self, pad_token_id: int):
            self.pad_token_id = pad_token_id

        def __call__(self, features):
            max_len = max(len(f["input_ids"]) for f in features)
            input_ids, labels, attention_mask = [], [], []
            for f in features:
                ids, lbl = f["input_ids"], f["labels"]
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

    collator = CompletionOnlyCollator(pad_token_id=tok.pad_token_id)

    training_args = TrainingArguments(
        output_dir=str(cfg.output_dir / "checkpoints"),
        per_device_train_batch_size=cfg.training.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.training.gradient_accumulation_steps,
        num_train_epochs=cfg.training.num_train_epochs,
        learning_rate=cfg.training.learning_rate,
        lr_scheduler_type=cfg.training.lr_scheduler_type,
        warmup_ratio=cfg.training.warmup_ratio,
        weight_decay=cfg.training.weight_decay,
        max_grad_norm=cfg.training.max_grad_norm,
        logging_steps=cfg.training.logging_steps,
        save_strategy="epoch",
        save_total_limit=1,
        seed=cfg.training.seed,
        bf16=cfg.training.bf16,
        gradient_checkpointing=cfg.training.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to=[],
        remove_unused_columns=False,
        optim=cfg.training.optim,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        data_collator=collator,
    )
    trainer.train()

    adapter_dir = cfg.output_dir / "adapter"
    model.save_pretrained(str(adapter_dir))
    tok.save_pretrained(str(adapter_dir))
    _LOG.info("saved adapter to %s", adapter_dir)
    return adapter_dir


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = train(cfg)
    print(json.dumps({"adapter": str(out)}))


if __name__ == "__main__":
    main()
