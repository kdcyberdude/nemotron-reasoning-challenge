"""TRL SFTTrainer wrapper, single YAML config -> adapter directory.

Locked defaults from the spec: rank=32, all-linear targets, alpha=64.
The YAML can override but the runner emits a warning if rank > 32.
"""
from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass, field, asdict
from pathlib import Path

import pandas as pd
import yaml
from datasets import Dataset


_LOG = logging.getLogger("ahc.train_sft")
_LOCKED_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


@dataclass
class LoRAConfig:
    r: int = 32
    alpha: int = 64
    dropout: float = 0.05
    target_modules: list[str] = field(default_factory=lambda: list(_LOCKED_TARGETS))


@dataclass
class TrainingConfig:
    num_train_epochs: int = 1
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.05
    logging_steps: int = 10
    save_steps: int = 200
    seed: int = 42
    bf16: bool = True
    max_seq_length: int = 4096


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
    """Format one (prompt, answer) row into a single 'text' field for SFT.

    The model is taught to emit `Therefore, the final answer is \\boxed{<answer>}.`
    after the prompt — matching the inference-time suffix protocol.
    """
    text = (
        f"{row['prompt']}\n\n"
        f"Therefore, the final answer is \\boxed{{{row['answer']}}}."
    )
    return {"text": text}


def build_dataset(data_path: Path) -> Dataset:
    df = pd.read_parquet(data_path)
    ds = Dataset.from_pandas(df[["prompt", "answer"]])
    return ds.map(format_row, remove_columns=ds.column_names)


def train(cfg: Config) -> Path:
    """Run SFT training. Returns the adapter output directory."""
    # Lazy imports — these load CUDA + heavy deps
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    (cfg.output_dir / "config.yaml").write_text(yaml.safe_dump(asdict(cfg), sort_keys=False))

    tok = AutoTokenizer.from_pretrained(cfg.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    mdl = AutoModelForCausalLM.from_pretrained(
        cfg.model,
        torch_dtype=torch.bfloat16 if cfg.training.bf16 else torch.float32,
        device_map="auto",
        trust_remote_code=True,
    )
    peft_cfg = LoraConfig(
        r=cfg.lora.r,
        lora_alpha=cfg.lora.alpha,
        lora_dropout=cfg.lora.dropout,
        target_modules=cfg.lora.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    mdl = get_peft_model(mdl, peft_cfg)
    mdl.print_trainable_parameters()

    ds = build_dataset(cfg.data)

    sft_cfg = SFTConfig(
        output_dir=str(cfg.output_dir / "checkpoints"),
        num_train_epochs=cfg.training.num_train_epochs,
        per_device_train_batch_size=cfg.training.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.training.gradient_accumulation_steps,
        learning_rate=cfg.training.learning_rate,
        warmup_ratio=cfg.training.warmup_ratio,
        logging_steps=cfg.training.logging_steps,
        save_steps=cfg.training.save_steps,
        seed=cfg.training.seed,
        bf16=cfg.training.bf16,
        max_seq_length=cfg.training.max_seq_length,
        report_to="none",
        dataset_text_field="text",
    )
    trainer = SFTTrainer(model=mdl, args=sft_cfg, train_dataset=ds, processing_class=tok)
    trainer.train()
    adapter_dir = cfg.output_dir / "adapter"
    trainer.save_model(str(adapter_dir))
    tok.save_pretrained(str(adapter_dir))
    return adapter_dir


def main():
    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = train(cfg)
    print(json.dumps({"adapter": str(out)}))


if __name__ == "__main__":
    main()
