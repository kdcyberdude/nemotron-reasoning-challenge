"""GRPO fine-tuning for bit_manipulation on Nemotron-H 4B.

Strategy: outcome-based RL — reward correct \boxed{8-bit-binary} answers, no trace required.
Starting from base model (not broken SFT checkpoint). GRPO explores its own reasoning strategy.

Nemotron-H quirks:
  - use_mamba_kernels=False at load (training only)
  - HF model.generate() is BROKEN for Nemotron-H — Mamba recurrent state not maintained between
    tokens, producing degenerate outputs. MUST use vLLM for rollout generation.
  - use_vllm=True, vllm_mode="colocate": vLLM runs in-process on the same GPU; trl syncs LoRA
    weights via merge_adapter() before each rollout batch.
  - lm_head excluded from LoRA targets: tie_word_embeddings=True + merge_adapter() desync
  - gradient_checkpointing_kwargs={"use_reentrant": False}

Dataset format: {"prompt": <pre-formatted string with enable_thinking=True>, "answer": "11100000"}
Reward: +1.0 correct boxed 8-bit answer, +0.05 8-bit format but wrong, 0.0 no format.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

BOXED_SUFFIX = (
    "\nPlease put your final answer inside `\\boxed{}`. "
    "For example: `\\boxed{your answer}`"
)
_BOXED_RE = re.compile(r"\\boxed\{([01]{8})\}")


def extract_boxed(text: str) -> str | None:
    m = _BOXED_RE.search(text)
    return m.group(1) if m else None


_debug_calls = 0  # only print first N reward calls


def bitman_reward(completions, answer, completion_ids=None, **kwargs) -> list[float]:
    """Hamming-distance reward for GRPO: matching_bits / 8.0 (0.0–1.0).

    Binary reward (JOB-300j) caused all-zero gradients: model in non-thinking mode
    is at ~0% exact-match accuracy per rollout, so all 4 rollouts score 0 →
    frac_reward_zero_std=1 → no GRPO gradient even after adding beta=0.04.
    Hamming gives dense signal even when all rollouts are wrong, and with beta=0.04
    (KL from reference) the entropy-collapse failure of JOB-300i is prevented.
    """
    global _debug_calls
    rewards = []
    do_debug = _debug_calls < 3
    _debug_calls += 1
    for i, (completion, gt) in enumerate(zip(completions, answer)):
        content = completion[0]["content"] if isinstance(completion, list) else completion
        extracted = extract_boxed(content)
        if do_debug and i == 0:
            print(f"[reward debug #{_debug_calls}] gt={gt!r}  extracted={extracted!r}")
            print(f"  content[:200]: {content[:200]!r}")
        if extracted is None:
            rewards.append(0.0)
        elif extracted == gt:
            rewards.append(1.0)
        else:
            matching = sum(a == b for a, b in zip(extracted, gt))
            rewards.append(matching / 8.0)
    return rewards


def load_corpus(paths: list[Path]) -> list[dict]:
    """Load all training examples from JSONL files. No trace filtering — GRPO makes its own."""
    rows = []
    seen_ids: set[str] = set()
    for p in paths:
        for line in p.open():
            d = json.loads(line)
            if d.get("in_held_out"):
                continue
            rid = d["id"]
            if rid in seen_ids:
                continue
            seen_ids.add(rid)
            rows.append({"id": rid, "prompt": d["prompt"], "answer": d["answer"]})
    return rows


def build_dataset(rows: list[dict], tokenizer, enable_thinking: bool = False):
    """Pre-apply the chat template so GRPOTrainer receives plain strings.

    enable_thinking=False (non-thinking mode): injects empty <think></think>,
    model outputs \boxed{} in ~14 tokens. Fast but train/eval mismatch since
    eval always uses thinking mode.

    enable_thinking=True (thinking mode): matches eval protocol exactly. Model
    generates a full reasoning trace then \boxed{XXXXXXXX}. Requires large
    max_completion_length (≥4096) to allow termination.
    """
    from datasets import Dataset

    records = []
    for r in rows:
        user_text = r["prompt"] + BOXED_SUFFIX
        messages = [{"role": "user", "content": user_text}]
        prompt_str = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        records.append({"prompt": prompt_str, "answer": r["answer"]})
    return Dataset.from_list(records)


def _patch_vllm_sync_only_lora_targets(target_modules_list: list[str]) -> None:
    """Patch trl VLLMGeneration.sync_weights to only push LoRA-adapted params.

    Default sync_weights loads ALL 263 HF params into vLLM. Mamba SSM params
    (A_log, D, dt_bias, conv1d) have vLLM weight loaders that apply irreversible
    transforms (A_log → -exp(A_log)). Re-loading raw values corrupts the model,
    producing all-newline output after the first sync. Non-LoRA params are frozen
    during training and already correct in vLLM from checkpoint load.
    """
    from trl.generation.vllm_generation import VLLMGeneration

    target_suffixes = tuple(f".{m}." for m in target_modules_list)
    target_endings = tuple(f".{m}" for m in target_modules_list)

    def _patched_sync(self):
        if self.mode == "colocate" and getattr(self, "enable_sleep_mode", False):
            from torch.cuda import empty_cache
            empty_cache()
            self.llm.wake_up(tags=["weights"])

        model = self.model
        model.merge_adapter()
        n_loaded = 0
        try:
            llm_model = self.llm.llm_engine.model_executor.driver_worker.model_runner.model
            for name, param in model.named_parameters():
                name = name.removeprefix("base_model.model.").replace(".base_layer", "")
                if model.prefix in name or "original_module" in name:
                    continue
                name = name.replace("_checkpoint_wrapped_module.", "").replace(
                    "modules_to_save.default.", ""
                )
                if not (
                    any(s in name for s in target_suffixes)
                    or any(name.endswith(s) for s in target_endings)
                ):
                    continue
                llm_model.load_weights([(name, param.data)])
                n_loaded += 1
            print(f"[sync-patch] synced {n_loaded} LoRA-target params to vLLM")
            self.llm.reset_prefix_cache()
        finally:
            model.unmerge_adapter()

    VLLMGeneration.sync_weights = _patched_sync
    print(f"[patch] VLLMGeneration.sync_weights → LoRA-only filter: {target_modules_list}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, nargs="+", required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--gpu-id", type=int, default=-1)
    ap.add_argument("--model", default="nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--num-generations", type=int, default=4,
                    help="Rollouts per prompt per GRPO step. Must divide generation_batch_size (=batch_size*grad_accum).")
    ap.add_argument("--max-completion-length", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=1,
                    help="Prompts per device per step (completions = batch_size × num_generations).")
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--optim", default="paged_adamw_8bit")
    ap.add_argument(
        "--target-modules", default="",
        help="Comma-separated LoRA targets. Default: in_proj+attention+MLP (exclude out_proj and lm_head).",
    )
    # vLLM colocate config (required: HF generate() is broken for Nemotron-H)
    ap.add_argument("--beta", type=float, default=0.04,
                    help="KL penalty coefficient vs reference model. 0.0=no KL (causes entropy collapse). 0.04=strong enough to prevent collapse.")
    ap.add_argument("--vllm-gpu-mem", type=float, default=0.30,
                    help="GPU memory fraction for vLLM colocate model (0.30=9.6GB on 32GB).")
    ap.add_argument("--vllm-max-model-len", type=int, default=1024,
                    help="vLLM max model length (prompt + completion tokens). Prompts ~250 tok + 14 completion = 264 total; 1024 sufficient and halves KV cache vs 2048.")
    ap.add_argument("--enable-thinking", action="store_true", default=False,
                    help="Use enable_thinking=True in chat template (matches eval protocol). Requires max_completion_length≥4096.")
    ap.add_argument("--save-steps", type=int, default=0,
                    help="Save checkpoint every N steps (0=epoch-only). Use 500 for long runs to survive crashes.")
    ap.add_argument("--init-adapter", type=Path, default=None,
                    help="Star-SFT adapter to merge into base weights before GRPO LoRA wrapping (star warmstart).")
    args = ap.parse_args()

    if args.gpu_id >= 0:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu_id))
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import torch
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    print(f"Model: {args.model}")
    print(f"GPU: CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'all')}")
    print(f"LoRA r={args.rank} α={args.alpha}  lr={args.lr}  epochs={args.epochs}")
    thinking_mode = "thinking" if args.enable_thinking else "non-thinking"
    print(f"GRPO: num_gen={args.num_generations}  max_comp={args.max_completion_length}  mode={thinking_mode}  beta={args.beta}")

    rows = load_corpus(args.corpus)
    print(f"Loaded {len(rows)} training prompts (held_out excluded)")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds = build_dataset(rows, tokenizer, enable_thinking=args.enable_thinking)
    print(f"Dataset size: {len(train_ds)}")
    print(f"  Sample prompt prefix (first 200 chars): {train_ds[0]['prompt'][:200]!r}")

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map={"": 0},
        use_mamba_kernels=False,
    )

    # Star warmstart: merge SFT adapter into base weights before GRPO LoRA wrapping
    if args.init_adapter is not None:
        import json as _json
        from safetensors.torch import load_file as _sf_load
        adapter_path = args.init_adapter
        print(f"Merging SFT adapter from {adapter_path} for star warmstart")
        with open(adapter_path / "adapter_config.json") as _f:
            _cfg = _json.load(_f)
        _scale = _cfg.get("lora_alpha", 8) / _cfg.get("r", 4)
        _adapter_sd = _sf_load(str(adapter_path / "adapter_model.safetensors"), device="cpu")
        _base_params = dict(model.named_parameters())
        _n = 0
        for _key, _lora_B in _adapter_sd.items():
            if "lora_B.weight" not in _key:
                continue
            _key_a = _key.replace("lora_B.weight", "lora_A.weight")
            if _key_a not in _adapter_sd:
                continue
            _lora_A = _adapter_sd[_key_a]
            _param_key = _key.replace("base_model.model.", "").replace(".lora_B.weight", ".weight")
            if _param_key not in _base_params:
                continue
            _p = _base_params[_param_key]
            _delta = (_lora_B.to(_p.dtype) @ _lora_A.to(_p.dtype)) * _scale
            with torch.no_grad():
                _p.data += _delta.to(_p.device)
            _n += 1
        print(f"Star warmstart: merged {_n} LoRA layers into base model weights")

    # Exclude out_proj (Mamba raw pointer) and lm_head (tie_word_embeddings desync during merge_adapter)
    target_modules = args.target_modules.split(",") if args.target_modules else [
        "k_proj", "o_proj", "in_proj", "q_proj", "up_proj", "v_proj", "down_proj",
    ]
    print(f"LoRA target_modules: {target_modules}")

    peft_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=0.0,
        bias="none",
        target_modules=target_modules,
        task_type="CAUSAL_LM",
    )

    grpo_config = GRPOConfig(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio,
        optim=args.optim,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        # GRPO-specific
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        top_p=args.top_p,
        # vLLM colocate: required because HF generate() breaks Nemotron-H's Mamba recurrent state
        # (produces all-newlines or garbled text). vLLM has native NemotronHForCausalLM support.
        use_vllm=True,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=args.vllm_gpu_mem,
        vllm_max_model_length=args.vllm_max_model_len,
        vllm_enable_sleep_mode=False,  # keep weights resident; sleep mode corrupts generation
        # IS correction disabled: vLLM Mamba CUDA kernel vs. HF PyTorch Mamba gives ~5 nats/token
        # logp difference → IS ratio = exp(-14×5) ≈ 1e-30 → gradient killed. With IS disabled and
        # grad_accum % generate_every == 0, trl uses ratio=1.0 (pure REINFORCE with normalized advantage).
        vllm_importance_sampling_correction=False,
        # KL penalty from reference model: prevents entropy collapse. JOB-300i (beta=0.0) collapsed
        # from entropy 4.3 → 0.001 nats by step 1300 with Hamming reward — model found trivial
        # "always output fixed string" local optimum. beta=0.04 keeps entropy near reference level.
        beta=args.beta,
        # No chat_template_kwargs: prompt is pre-formatted with enable_thinking=False in build_dataset
        logging_steps=1,
        save_strategy="steps" if args.save_steps > 0 else "epoch",
        save_steps=args.save_steps if args.save_steps > 0 else 500,
        save_total_limit=2,
        report_to=[],
        remove_unused_columns=False,
    )

    _patch_vllm_sync_only_lora_targets(target_modules)

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=bitman_reward,
        args=grpo_config,
        train_dataset=train_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    # Coverage check before training
    try:
        from peft.tuners.lora import Linear as LoraLinear
        n_lora_wrapped = sum(1 for _ in trainer.model.modules() if isinstance(_, LoraLinear))
        trainable_pct = (
            100 * sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
            / sum(p.numel() for p in trainer.model.parameters())
        )
        print(f"  Trainable params: {trainable_pct:.2f}%  LoRA-wrapped modules: {n_lora_wrapped}")
        if trainable_pct < 0.3:
            print("WARNING: < 0.3% trainable — verify target_modules covers in_proj.")
    except Exception as e:
        print(f"  (skip coverage check: {e})")

    trainer.train()

    adapter_out = args.output_dir / "adapter"
    trainer.model.save_pretrained(str(adapter_out))
    tokenizer.save_pretrained(str(adapter_out))
    print(f"Saved GRPO adapter to: {adapter_out}")


if __name__ == "__main__":
    main()
