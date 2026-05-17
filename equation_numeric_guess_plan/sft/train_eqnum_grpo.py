"""GRPO training for equation_numeric on Nemotron-3-Nano-4B.

Reward signal:
  1.0 — model emits \\boxed{answer} that matches gold (via is_correct)
  0.1 — model emits \\boxed{anything} but wrong (partial: termination credit)
  0.0 — no \\boxed{} in output

Starting point: base 4B Nemotron + fresh LoRA (r=4 α=8).
Optionally warm-start from a prior SFT adapter via --init-adapter (merged before GRPO LoRA).

Design rationale:
  Teacher distillation (JOB-015/016) showed that even R1-Distill 32B and Qwen3-30B only accept
  ~5% of real equation_numeric puzzles — not enough traces for meaningful SFT. GRPO sidesteps
  the teacher entirely: the 4B student attempts each real puzzle and is rewarded only when correct.
  At ~16% holdout_real, there is enough positive signal for RL to bootstrap.

Usage:
  CUDA_VISIBLE_DEVICES=N uv run python equation_numeric_guess_plan/sft/train_eqnum_grpo.py \\
      --corpus equation_numeric_guess_plan/data/train_for_teacher.jsonl \\
      --output-dir equation_numeric_guess_plan/runs/05_grpo/real732_grpo_r4 \\
      [--init-adapter equation_numeric_guess_plan/runs/03_synthetic_data/synth5k_r16_e1/adapter] \\
      --gpu-id -1
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from equation_numeric_guess_plan.eqnum.score import extract_boxed
from equation_numeric_guess_plan.eqnum.verifier import is_correct

BOXED_SUFFIX = (
    "\nPlease put your final answer inside \\boxed{}. "
    "For example: \\boxed{your answer}"
)


_REWARD_DEBUG_STEP = [0]

def eqnum_reward(completions: list[str], **kwargs) -> list[float]:
    """TRL reward function: 1.0 correct boxed, 0.0 else (binary)."""
    answers = kwargs["answer"]
    rewards = []
    _REWARD_DEBUG_STEP[0] += 1
    if _REWARD_DEBUG_STEP[0] <= 3:
        print(f"\n[DEBUG step={_REWARD_DEBUG_STEP[0]}] completions[0] repr: {completions[0]!r}", flush=True)
        print(f"[DEBUG step={_REWARD_DEBUG_STEP[0]}] gold[0]: {answers[0]!r}", flush=True)
    for completion, gold in zip(completions, answers):
        # Nemotron tokenizer encodes \b as \x08 in context after </think>;
        # normalize so extract_boxed regex can match \boxed{N}
        normalized = completion.replace('\x08', '\\b')
        extracted = extract_boxed(normalized)
        if extracted is not None and is_correct(extracted, gold):
            rewards.append(1.0)
        else:
            rewards.append(0.0)
    return rewards


def load_prompts(corpus: Path, tokenizer, enable_thinking: bool = False) -> list[dict]:
    """Load equation_numeric problems, wrapping each in the Nemotron chat template."""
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
                    enable_thinking=enable_thinking,
                )
            except Exception:
                formatted = user_content
            rows.append({"prompt": formatted, "answer": str(obj["answer"])})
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
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--num-generations", type=int, default=8,
                    help="Rollouts per prompt per step")
    ap.add_argument("--max-completion-length", type=int, default=512,
                    help="Token budget per rollout")
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--beta", type=float, default=0.01,
                    help="KL penalty coefficient")
    ap.add_argument("--batch-size", type=int, default=1,
                    help="Prompts per gradient step (GRPO is memory-heavy)")
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--use-vllm", action="store_true", default=False)
    ap.add_argument("--vllm-gpu-mem", type=float, default=0.45)
    ap.add_argument("--grad-ckpt", action="store_true", default=False)
    ap.add_argument("--enable-thinking", action="store_true", default=False,
                    help="Enable Nemotron thinking mode (longer CoT chains, needs larger --max-completion-length)")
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

    rows = load_prompts(args.corpus, tokenizer, enable_thinking=args.enable_thinking)
    print(f"Loaded {len(rows)} equation_numeric problems (enable_thinking={args.enable_thinking})")
    print(f"Sample prompt[:120]: {rows[0]['prompt'][:120]!r}")
    ds = Dataset.from_list(rows)

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map={"": 0},
    )
    model.config.use_cache = False

    # Fix Nemotron-H generate() cache threading (same root causes as cipher GRPO).
    import sys as _sys
    _hub_mod = _sys.modules.get(type(model).__module__)
    assert _hub_mod is not None and hasattr(_hub_mod, "HybridMambaAttentionDynamicCache"), (
        "HybridMambaAttentionDynamicCache not found — cache fix cannot be applied"
    )
    _HybridCache = _hub_mod.HybridMambaAttentionDynamicCache
    _hub_model = model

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

    _orig_prepare = model.prepare_inputs_for_generation
    _PREPARE_CALL_COUNT = [0]
    def _fixed_prepare(input_ids, past_key_values=None, cache_params=None, **kwargs):
        _PREPARE_CALL_COUNT[0] += 1
        # Log first 3 calls to diagnose what TRL passes vs. direct calls
        if _PREPARE_CALL_COUNT[0] <= 3:
            pv_type = type(past_key_values).__name__ if past_key_values is not None else "None"
            cp_type = type(cache_params).__name__ if cache_params is not None else "None"
            ids_shape = input_ids.shape if hasattr(input_ids, 'shape') else "?"
            print(f"[FIX call#{_PREPARE_CALL_COUNT[0]}] ids={ids_shape} pv={pv_type} cp={cp_type}", flush=True)
        if past_key_values is not None and not isinstance(past_key_values, _HybridCache):
            past_key_values = None
        if cache_params is not None and not isinstance(cache_params, _HybridCache):
            cache_params = None
        if past_key_values is None and cache_params is not None:
            past_key_values = cache_params
        model_inputs = _orig_prepare(input_ids, past_key_values=past_key_values, **kwargs)
        if "past_key_values" in model_inputs:
            model_inputs["cache_params"] = model_inputs.pop("past_key_values")
        return model_inputs
    model.prepare_inputs_for_generation = _fixed_prepare

    # Verify cache fix before PEFT wrapping.
    _test_ids = tokenizer("Hello, world!", return_tensors="pt").to(model.device)["input_ids"]
    with torch.no_grad():
        _test_out = model.generate(_test_ids, max_new_tokens=20, do_sample=False)
    _test_text = tokenizer.decode(_test_out[0, _test_ids.shape[1]:])
    newline_frac = _test_text.count("\n") / max(len(_test_text), 1)
    print(f"Generation sanity check: {_test_text[:120]!r}  (\\n frac={newline_frac:.2f})")
    if newline_frac > 0.7:
        raise RuntimeError(f"Nemotron-H cache fix failed — doom-loop: {_test_text!r}")
    print("Cache fix verified.")

    # Optionally merge a prior SFT adapter (warm start).
    if args.init_adapter is not None:
        import json as _json
        from safetensors.torch import load_file as _sf_load

        adapter_path = args.init_adapter
        print(f"Merging SFT adapter from {adapter_path} (warm start)")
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
        print(f"SFT adapter merged ({_n} LoRA layers)")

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
        reward_funcs=[eqnum_reward],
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
