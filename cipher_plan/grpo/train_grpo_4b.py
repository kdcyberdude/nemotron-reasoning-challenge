"""GRPO training for cipher decryption on Nemotron-3-Nano-4B.

Reward signal:
  1.0 — model emits \\boxed{answer} that matches ground truth
  0.1 — model emits \\boxed{anything} but content is wrong (partial: termination credit)
  0.0 — model never emits \\boxed{}

Starting point: base Nemotron-4B + fresh LoRA (r=4 α=8).
Optionally warm-start from a prior SFT adapter via --init-adapter (merged before GRPO LoRA).

Design rationale:
  SFT answer-only was plateaued at 7.58% because it mixed (1) a termination signal
  with (2) an answer-distribution memorization signal. GRPO with the above reward
  only rewards correct σ-derivation, fully decoupling the two signals.

Usage:
  CUDA_VISIBLE_DEVICES=N uv run python cipher_plan/grpo/train_grpo_4b.py \\
      --corpus cipher_plan/data/corpora/answer_only.jsonl \\
      --output-dir cipher_plan/grpo/runs/run-<ts> \\
      [--init-adapter cipher_plan/sft/runs/run-XXXXXX-answeronly-r4-e1/adapter] \\
      --gpu-id -1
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

# Match the Kaggle inference protocol exactly (from cipher_plan/inference/run_inference.py)
BOXED_SUFFIX = (
    "\nPlease put your final answer inside `\\boxed{}`. "
    "For example: `\\boxed{your answer}`"
)


def extract_boxed(text: str) -> str | None:
    m = re.search(r"\\boxed\{([^}]+)\}", text)
    return m.group(1).strip() if m else None


def cipher_reward(completions: list[str], **kwargs) -> list[float]:
    """TRL reward function: 1.0 correct boxed, 0.1 wrong boxed, 0.0 no boxed."""
    answers = kwargs["answer"]
    rewards = []
    for completion, answer in zip(completions, answers):
        extracted = extract_boxed(completion)
        if extracted is not None and extracted.lower() == answer.lower():
            rewards.append(1.0)
        elif extracted is not None:
            rewards.append(0.1)
        else:
            rewards.append(0.0)
    return rewards


def load_prompts(corpus: Path, tokenizer) -> list[dict]:
    """Load cipher problems, pre-formatting each prompt using the Kaggle chat template."""
    rows = []
    with corpus.open() as f:
        for line in f:
            obj = json.loads(line)
            user_content = obj["prompt"] + BOXED_SUFFIX
            try:
                formatted = tokenizer.apply_chat_template(
                    [{"role": "user", "content": user_content}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=True,
                )
            except Exception:
                formatted = user_content
            rows.append({"prompt": formatted, "answer": obj["answer"]})
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--gpu-id", type=int, default=-1)
    ap.add_argument("--model", default="nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16")
    ap.add_argument("--init-adapter", type=Path, default=None,
                    help="Merge this SFT LoRA into base weights before GRPO (warm start)")
    ap.add_argument("--rank", type=int, default=4)
    ap.add_argument("--alpha", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=500)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--num-generations", type=int, default=8,
                    help="Rollouts per prompt per step")
    ap.add_argument("--max-completion-length", type=int, default=512,
                    help="Token budget for each rollout (shorter = faster + less doom-looping)")
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--beta", type=float, default=0.01,
                    help="KL penalty coefficient (0 = no KL)")
    ap.add_argument("--batch-size", type=int, default=1,
                    help="Prompts per gradient step (GRPO is memory-heavy)")
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--use-vllm", action="store_true", default=False,
                    help="Use vLLM colocate mode for faster rollout generation")
    ap.add_argument("--vllm-gpu-mem", type=float, default=0.45,
                    help="vLLM GPU memory fraction (colocate mode); default 0.45")
    ap.add_argument("--grad-ckpt", action="store_true", default=False,
                    help="Enable gradient checkpointing (saves memory for long completions)")
    args = ap.parse_args(argv)

    if args.gpu_id >= 0:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu_id))
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    print(f"Model: {args.model}")
    print(f"GPU: CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'all')}")
    print(f"LoRA r={args.rank} α={args.alpha}  max_steps={args.max_steps}  lr={args.lr}")
    print(f"Rollouts: {args.num_generations}×{args.max_completion_length} tok @ T={args.temperature}  vllm={args.use_vllm}")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    rows = load_prompts(args.corpus, tokenizer)
    print(f"Loaded {len(rows)} cipher problems")
    print(f"Sample prompt[:120]: {rows[0]['prompt'][:120]!r}")
    ds = Dataset.from_list(rows)

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map={"": 0},
    )
    model.config.use_cache = False

    # Fix Nemotron-H generate() cache threading.
    # Root cause A: HF's generate() pre-creates an empty DynamicCache and passes it as
    #   past_key_values= on step 1. The hub model's forward() takes cache_params=, not
    #   past_key_values=, so the DynamicCache ends up in **kwargs and is ignored.
    # Root cause B: HF's _update_model_kwargs_for_generation() extracts output.cache_params and
    #   sets model_kwargs["cache_params"]. On step 2+, prepare_inputs_for_generation() is called
    #   with cache_params= in kwargs but only reads past_key_values= → creates a new
    #   HybridMambaAttentionDynamicCache every decode step → SSM state reset → doom-loop.
    # Fix: (1) in prepare_inputs_for_generation, discard non-Hybrid caches and redirect
    #   cache_params kwarg to past_key_values. (2) in forward, redirect past_key_values to
    #   cache_params and replace any wrong cache type with the proper Hybrid one.
    import sys as _sys
    _hub_mod = _sys.modules.get(type(model).__module__)
    assert _hub_mod is not None and hasattr(_hub_mod, "HybridMambaAttentionDynamicCache"), (
        "HybridMambaAttentionDynamicCache not found — cache fix cannot be applied"
    )
    _HybridCache = _hub_mod.HybridMambaAttentionDynamicCache
    _hub_model = model  # capture before PEFT reassigns the variable

    # Fix HybridMambaAttentionDynamicCache — three bugs in the hub model's generation path
    # (never tested; all discovered during GRPO rollout debugging):
    #   1. __init__ reads conv_kernel_size from config but never stores self.conv_kernel_size,
    #      yet cuda_kernels_forward and torch_forward both access cache_params.conv_kernel_size.
    #   2. update_conv_state uses self.conv_states.device but conv_states is a list, not tensor.
    #   3. update_ssm_state uses self.ssm_states.device — same list-vs-tensor bug.
    _orig_cache_init = _HybridCache.__init__
    def _patched_cache_init(self, config, batch_size, dtype=torch.float16, device=None):
        _orig_cache_init(self, config, batch_size, dtype, device)
        self.conv_kernel_size = config.conv_kernel
    _HybridCache.__init__ = _patched_cache_init

    def _fixed_update_conv_state(self, layer_idx, new_conv_state, cache_init=False):
        if cache_init:
            self.conv_states[layer_idx] = new_conv_state.to(self.conv_states[layer_idx].device)
        else:
            self.conv_states[layer_idx] = self.conv_states[layer_idx].roll(shifts=-1, dims=-1)
            self.conv_states[layer_idx][:, :, -1] = new_conv_state[:, 0, :].to(
                self.conv_states[layer_idx].device
            )
        return self.conv_states[layer_idx]
    _HybridCache.update_conv_state = _fixed_update_conv_state

    def _fixed_update_ssm_state(self, layer_idx, new_ssm_state):
        self.ssm_states[layer_idx] = new_ssm_state.to(self.ssm_states[layer_idx].device)
        return self.ssm_states[layer_idx]
    _HybridCache.update_ssm_state = _fixed_update_ssm_state

    # Fix prepare_inputs_for_generation: route cache correctly and return it under
    # "cache_params" (not "past_key_values") so HF calls forward(cache_params=...) directly.
    # Using **kwargs (not **kw) so HF's _validate_model_kwargs sees "kwargs" in the signature,
    # enabling the looser check that includes forward's explicit parameters (e.g. attention_mask).
    _orig_prepare = model.prepare_inputs_for_generation
    def _fixed_prepare(input_ids, past_key_values=None, cache_params=None, **kwargs):
        # Discard non-Hybrid caches (HF may pass a plain DynamicCache on step 1)
        if past_key_values is not None and not isinstance(past_key_values, _HybridCache):
            past_key_values = None
        if cache_params is not None and not isinstance(cache_params, _HybridCache):
            cache_params = None
        # Step 2+: HF routes the output cache via "cache_params" kwarg; redirect
        if past_key_values is None and cache_params is not None:
            past_key_values = cache_params
        model_inputs = _orig_prepare(input_ids, past_key_values=past_key_values, **kwargs)
        # Rename "past_key_values" → "cache_params" in model_inputs so HF calls
        # forward(cache_params=<HybridCache>) directly (hub model's forward takes cache_params).
        if "past_key_values" in model_inputs:
            model_inputs["cache_params"] = model_inputs.pop("past_key_values")
        return model_inputs
    model.prepare_inputs_for_generation = _fixed_prepare

    # Verify: generation must produce non-degenerate tokens before PEFT wrapping.
    _test_ids = tokenizer("Hello, world!", return_tensors="pt").to(model.device)["input_ids"]
    with torch.no_grad():
        _test_out = model.generate(_test_ids, max_new_tokens=20, do_sample=False)
    _test_text = tokenizer.decode(_test_out[0, _test_ids.shape[1]:])
    newline_frac = _test_text.count("\n") / max(len(_test_text), 1)
    print(f"Generation sanity check: {_test_text[:120]!r}  (\\n frac={newline_frac:.2f})")
    if newline_frac > 0.7:
        raise RuntimeError(f"Nemotron-H cache fix failed — model still doom-loops: {_test_text!r}")
    print("Cache fix verified: generation looks coherent.")

    # Optionally merge a prior SFT adapter (warm start).
    # Use manual safetensors merge to avoid PEFT WeightConverter version mismatch.
    if args.init_adapter is not None:
        import json as _json
        from safetensors.torch import load_file as _sf_load

        adapter_path = args.init_adapter
        print(f"Merging SFT adapter from {adapter_path} for warm start (manual merge)")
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
        print(f"SFT adapter merged into base weights ({_n} LoRA layers)")

        # vLLM colocate reads model.name_or_path to load weights — without saving,
        # it fetches the original base model from HF, ignoring the in-memory merge.
        if args.use_vllm:
            _merged_path = args.output_dir / "merged_warm_start"
            _merged_path.mkdir(parents=True, exist_ok=True)
            print(f"Saving merged model for vLLM: {_merged_path}")
            # Fix generation_config before saving (top_p=0.95 requires do_sample=True)
            if hasattr(model, "generation_config"):
                model.generation_config.do_sample = True
            # Hub model has _tied_weights_keys as nested lists; clear it to avoid
            # save_pretrained crashing in transformers remove_tied_weights_from_state_dict
            _orig_tied = getattr(model, "_tied_weights_keys", None)
            model._tied_weights_keys = []
            try:
                model.save_pretrained(str(_merged_path), safe_serialization=True)
            finally:
                if _orig_tied is not None:
                    model._tied_weights_keys = _orig_tied
            tokenizer.save_pretrained(str(_merged_path))
            model.config._name_or_path = str(_merged_path)
            print(f"vLLM will load from: {_merged_path}")

    # Apply fresh GRPO LoRA (same targets as SFT; exclude out_proj per Nemotron-H docs)
    lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=0.0,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    # PEFT's class hierarchy picks up PreTrainedModel.prepare_inputs_for_generation (the default
    # no-op), overriding the hub model's implementation. Re-apply our fixed version so that
    # generate() on the PEFT model still uses the proper HybridMambaAttentionDynamicCache.
    model.prepare_inputs_for_generation = _fixed_prepare

    grpo_config = GRPOConfig(
        output_dir=str(args.output_dir),
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=20,
        max_grad_norm=1.0,
        bf16=True,
        gradient_checkpointing=args.grad_ckpt,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        beta=args.beta,
        use_vllm=args.use_vllm,
        vllm_mode="colocate" if args.use_vllm else None,
        vllm_gpu_memory_utilization=args.vllm_gpu_mem if args.use_vllm else 0.3,
        vllm_max_model_length=8192 if args.use_vllm else None,
        vllm_enable_sleep_mode=True if args.use_vllm else False,
        report_to=[],
        logging_steps=1,
        save_strategy="steps",
        save_steps=100,
        save_total_limit=2,
        log_completions=True,
        num_completions_to_print=2,
    )

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[cipher_reward],
        args=grpo_config,
        train_dataset=ds,
        processing_class=tokenizer,
    )

    print("Starting GRPO training...")
    trainer.train()

    adapter_path = args.output_dir / "adapter"
    model.save_pretrained(str(adapter_path))
    tokenizer.save_pretrained(str(adapter_path))
    print(f"Saved adapter to: {adapter_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
