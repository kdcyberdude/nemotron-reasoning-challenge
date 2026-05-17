"""GRPO training for cryptarithm_guess on Nemotron-3-Nano-4B.

Reward signal:
  1.0 — model emits \\boxed{answer} that exactly matches gold cipher string
  0.1 — model emits \\boxed{anything} but content is wrong (termination credit)
  0.0 — model never emits \\boxed{}

Curriculum:
  Phase 1 (--phase1-steps): use only n_hits=1 training puzzles (unique solution)
  Phase 2 (remaining): all training puzzles

Usage:
  CUDA_VISIBLE_DEVICES=3 CUDA_DEVICE_ORDER=PCI_BUS_ID \\
  python cryptarithm_guess_plan/scripts/train_cg_grpo.py \\
      --output-dir cryptarithm_guess_plan/grpo/runs/run-<ts> \\
      --max-steps 300
"""
from __future__ import annotations

import argparse
import csv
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


def extract_boxed(text: str) -> str | None:
    m = re.search(r"\\boxed\{([^}]*)\}", text)
    return m.group(1).strip() if m else None


def cg_reward(completions: list[str], **kwargs) -> list[float]:
    """Exact match reward: 1.0 correct boxed, 0.1 wrong boxed, 0.0 no boxed."""
    answers = kwargs["answer"]
    rewards = []
    for completion, answer in zip(completions, answers):
        extracted = extract_boxed(completion)
        if extracted is not None and extracted == answer:
            rewards.append(1.0)
        elif extracted is not None:
            rewards.append(0.1)
        else:
            rewards.append(0.0)
    return rewards


def load_corpus(base: Path, phase: str = "all", gold_bijections_path: Path | None = None):
    """Load cryptarithm_guess training puzzles.

    phase: 'easy' (n_hits=1 only), 'all' (all training puzzles)
    """
    splits_path = base / "cryptarithm_guess_plan/data/splits/guess_splits.json"
    splits = json.load(open(splits_path))
    train_ids = set(splits["guess_train"])
    val_ids = set(splits["guess_val"])

    # Load gold n_hits if available (for phase filtering)
    nhits = {}
    if gold_bijections_path and gold_bijections_path.exists():
        with open(gold_bijections_path) as f:
            for line in f:
                r = json.loads(line)
                nhits[r["id"]] = r.get("n_hits", -1)

    # Load prompt + answer from train.csv
    rows = {}
    with open(base / "dataset/train.csv") as f:
        for row in csv.DictReader(f):
            if row["id"] in train_ids:
                rows[row["id"]] = row

    # Filter by phase
    if phase == "easy":
        ids = [pid for pid in train_ids if nhits.get(pid, -1) == 1]
        print(f"Phase 'easy': {len(ids)} n_hits=1 puzzles")
    else:
        ids = list(train_ids)
        print(f"Phase 'all': {len(ids)} training puzzles")

    return rows, ids, val_ids


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--base", type=Path, default=REPO)
    ap.add_argument("--model", default="nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--max-completion-length", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--beta", type=float, default=0.01)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--phase1-steps", type=int, default=0,
                    help="Steps to train on easy (n_hits=1) puzzles before switching to all. 0=skip.")
    ap.add_argument("--gpu-id", type=int, default=-1)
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

    gold_bij_path = args.base / "cryptarithm_guess_plan/data/gold_bijections.jsonl"

    print(f"Model: {args.model}")
    print(f"GPU: CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'all')}")
    print(f"LoRA r={args.rank} α={args.alpha}  max_steps={args.max_steps}  lr={args.lr}")
    print(f"Rollouts: {args.num_generations}×{args.max_completion_length} tok @ T={args.temperature}")
    print(f"Phase1 steps: {args.phase1_steps}")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load dataset (phase 1: easy; train on easy first if phase1_steps > 0)
    rows, train_ids, val_ids = load_corpus(args.base, "all", gold_bij_path)

    def make_ds(ids):
        ds_rows = []
        for pid in ids:
            row = rows.get(pid, {})
            prompt_text = row.get("prompt", "") + BOXED_SUFFIX
            try:
                formatted = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt_text}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=True,
                )
            except Exception:
                formatted = prompt_text
            ds_rows.append({"prompt": formatted, "answer": row.get("answer", "")})
        return Dataset.from_list(ds_rows)

    ds_all = make_ds(train_ids)

    # Load n_hits=1 easy ids for phase 1
    if args.phase1_steps > 0:
        nhits = {}
        with open(gold_bij_path) as f:
            for line in f:
                r = json.loads(line)
                nhits[r["id"]] = r.get("n_hits", -1)
        easy_ids = [pid for pid in train_ids if nhits.get(pid, -1) == 1]
        ds_easy = make_ds(easy_ids)
        print(f"Easy dataset: {len(easy_ids)} puzzles")
    else:
        ds_easy = None

    print(f"Full dataset: {len(train_ids)} puzzles")
    print(f"Sample prompt: {ds_all[0]['prompt'][:200]!r}")

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map={"": 0},
    )
    model.config.use_cache = False

    # Nemotron-H cache fix (critical — prevents doom-loop in generate())
    import sys as _sys
    _hub_mod = _sys.modules.get(type(model).__module__)
    assert _hub_mod is not None and hasattr(_hub_mod, "HybridMambaAttentionDynamicCache"), (
        "HybridMambaAttentionDynamicCache not found — cache fix cannot be applied"
    )
    _HybridCache = _hub_mod.HybridMambaAttentionDynamicCache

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
    def _fixed_prepare(input_ids, past_key_values=None, cache_params=None, **kwargs):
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

    # Sanity check generation
    _test_ids = tokenizer("Hello, world!", return_tensors="pt").to(model.device)["input_ids"]
    with torch.no_grad():
        _test_out = model.generate(_test_ids, max_new_tokens=20, do_sample=False)
    _test_text = tokenizer.decode(_test_out[0, _test_ids.shape[1]:])
    newline_frac = _test_text.count("\n") / max(len(_test_text), 1)
    print(f"Generation check: {_test_text[:80]!r}  (\\n frac={newline_frac:.2f})")
    if newline_frac > 0.7:
        raise RuntimeError(f"Cache fix failed — doom-loop detected: {_test_text!r}")
    print("Cache fix OK.")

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

    def make_grpo_config(output_dir, max_steps):
        # trl 1.4.0: generation_batch_size = per_device_train_batch_size * grad_accum
        # Constraint: generation_batch_size % num_generations == 0
        # With batch=1, grad_accum=4: gen_batch=4, so num_generations must divide 4
        # Use num_generations=4 (4 rollouts per prompt — adequate signal)
        effective_num_gen = min(args.num_generations, args.batch_size * args.grad_accum)
        # Round down to largest divisor of (batch_size * grad_accum)
        gen_batch = args.batch_size * args.grad_accum
        while gen_batch % effective_num_gen != 0:
            effective_num_gen -= 1
        effective_num_gen = max(effective_num_gen, 2)

        cfg = dict(
            output_dir=str(output_dir),
            max_steps=max_steps,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            warmup_steps=10,
            max_grad_norm=1.0,
            bf16=True,
            num_generations=effective_num_gen,
            max_completion_length=args.max_completion_length,
            temperature=args.temperature,
            beta=args.beta,
            report_to=[],
            logging_steps=5,
            save_strategy="steps",
            save_steps=50,
            save_total_limit=2,
        )
        print(f"GRPO config: num_generations={effective_num_gen} gen_batch={gen_batch}")
        # Try adding log_completions (not in all trl versions)
        try:
            return GRPOConfig(**cfg, log_completions=True, num_completions_to_print=2)
        except TypeError:
            return GRPOConfig(**cfg)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Phase 1: easy puzzles
    if args.phase1_steps > 0 and ds_easy is not None and len(ds_easy) > 0:
        print(f"\n=== Phase 1: {args.phase1_steps} steps on {len(ds_easy)} easy puzzles ===")
        cfg1 = make_grpo_config(args.output_dir / "phase1", args.phase1_steps)
        trainer1 = GRPOTrainer(
            model=model,
            reward_funcs=[cg_reward],
            args=cfg1,
            train_dataset=ds_easy,
            processing_class=tokenizer,
        )
        trainer1.train()
        print("Phase 1 complete.")

    # Phase 2: all puzzles
    remaining_steps = args.max_steps - args.phase1_steps
    print(f"\n=== Phase 2: {remaining_steps} steps on {len(ds_all)} puzzles ===")
    cfg2 = make_grpo_config(args.output_dir / "phase2", remaining_steps)
    trainer2 = GRPOTrainer(
        model=model,
        reward_funcs=[cg_reward],
        args=cfg2,
        train_dataset=ds_all,
        processing_class=tokenizer,
    )
    trainer2.train()

    adapter_path = args.output_dir / "adapter"
    model.save_pretrained(str(adapter_path))
    tokenizer.save_pretrained(str(adapter_path))
    print(f"\nSaved adapter: {adapter_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
