"""Direct generation diagnostic — bypasses TRL to isolate Nemotron-H cache fix.

Tests whether the model generates \\boxed{N} format when called directly
(not through TRL's _generate_single_turn). If yes, the bug is in TRL's
call path. If no, the cache fix itself is broken.

Usage:
  CUDA_VISIBLE_DEVICES=0 uv run python equation_numeric_guess_plan/sft/debug_grpo_generation.py
"""
from __future__ import annotations
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from safetensors.torch import load_file as sf_load
import json

MODEL = "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16"
ADAPTER = REPO / "equation_numeric_guess_plan/runs/03_synthetic_data/synth5k_r16_e1/adapter"
# One synthetic puzzle prompt (first row of synth_v1.jsonl, pre-formatted)
CORPUS = REPO / "equation_numeric_guess_plan/data/synth1k_real732_mixed.jsonl"

BOXED_SUFFIX = (
    "\nPlease put your final answer inside \\boxed{}. "
    "For example: \\boxed{your answer}"
)

def main():
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    print(f"Loading tokenizer from {MODEL}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load first puzzle from corpus and format it
    with CORPUS.open() as f:
        row = json.loads(f.readline())
    user_content = row["prompt"] + BOXED_SUFFIX
    gold = str(row["answer"])
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_content}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    print(f"\nPrompt tail (last 200 chars): {prompt[-200:]!r}")
    print(f"Gold answer: {gold!r}")

    print(f"\nLoading model...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map={"": 0},
    )
    model.config.use_cache = False

    # === Apply Nemotron-H cache fix (identical to train_eqnum_grpo.py) ===
    _hub_mod = sys.modules.get(type(model).__module__)
    assert _hub_mod is not None and hasattr(_hub_mod, "HybridMambaAttentionDynamicCache"), (
        "HybridMambaAttentionDynamicCache not found"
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

    # Sanity check
    _test_ids = tokenizer("Hello, world!", return_tensors="pt").to(model.device)["input_ids"]
    with torch.no_grad():
        _test_out = model.generate(_test_ids, max_new_tokens=20, do_sample=False)
    _test_text = tokenizer.decode(_test_out[0, _test_ids.shape[1]:])
    newline_frac = _test_text.count("\n") / max(len(_test_text), 1)
    print(f"\nSanity check (no adapter): {_test_text[:120]!r}  (\\n frac={newline_frac:.2f})")
    if newline_frac > 0.7:
        raise RuntimeError(f"Cache fix failed (no adapter) — doom-loop: {_test_text!r}")
    print("Cache fix verified (no adapter).")

    # === Merge SFT adapter manually ===
    print(f"\nMerging adapter from {ADAPTER}")
    with open(ADAPTER / "adapter_config.json") as f:
        cfg = json.load(f)
    scale = cfg.get("lora_alpha", 8) / cfg.get("r", 4)
    adapter_sd = sf_load(str(ADAPTER / "adapter_model.safetensors"), device="cpu")
    base_params = dict(model.named_parameters())
    n = 0
    for key, lora_B in adapter_sd.items():
        if "lora_B.weight" not in key:
            continue
        key_a = key.replace("lora_B.weight", "lora_A.weight")
        if key_a not in adapter_sd:
            continue
        lora_A = adapter_sd[key_a]
        param_key = key.replace("base_model.model.", "").replace(".lora_B.weight", ".weight")
        if param_key not in base_params:
            continue
        p = base_params[param_key]
        delta = (lora_B.to(p.dtype) @ lora_A.to(p.dtype)) * scale
        with torch.no_grad():
            p.data += delta.to(p.device)
        n += 1
    print(f"Merged {n} LoRA layers (scale={scale:.2f})")

    # Sanity check after adapter merge
    with torch.no_grad():
        _test_out2 = model.generate(_test_ids, max_new_tokens=20, do_sample=False)
    _test_text2 = tokenizer.decode(_test_out2[0, _test_ids.shape[1]:])
    newline_frac2 = _test_text2.count("\n") / max(len(_test_text2), 1)
    print(f"Sanity check (with adapter): {_test_text2[:120]!r}  (\\n frac={newline_frac2:.2f})")
    if newline_frac2 > 0.7:
        raise RuntimeError(f"Cache fix failed (with adapter) — doom-loop: {_test_text2!r}")

    # === Test generation from actual puzzle prompt ===
    print(f"\n{'='*60}")
    print("TEST: Direct generation from puzzle prompt (T=1.5, 8 samples)")
    print(f"{'='*60}")

    # Tokenize exactly as TRL does (no add_special_tokens override)
    enc = tokenizer(text=[prompt])["input_ids"]
    input_ids = torch.tensor(enc, device=model.device)
    print(f"Prompt token count: {input_ids.shape[1]}")
    print(f"Last 10 tokens: {input_ids[0, -10:].tolist()}")
    print(f"Last 10 decoded: {[tokenizer.decode([t]) for t in input_ids[0, -10:].tolist()]}")

    # Generate 8 samples individually (simulating GRPO's per-rollout generation)
    model.eval()
    results = []
    for i in range(8):
        with torch.no_grad():
            out = model.generate(
                input_ids,
                max_new_tokens=512,
                do_sample=True,
                temperature=1.5,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        completion_ids = out[0, input_ids.shape[1]:]
        completion_text = tokenizer.decode(completion_ids, skip_special_tokens=True)
        first5_ids = completion_ids[:5].tolist()
        first5_toks = [tokenizer.decode([t]) for t in first5_ids]
        results.append((completion_text, first5_ids, first5_toks))
        print(f"\nSample {i}: repr={completion_text!r}")
        print(f"  first5 ids: {first5_ids}")
        print(f"  first5 toks: {first5_toks}")

    # Now batch-generate (simulating how TRL actually does it — left-padded batch)
    print(f"\n{'='*60}")
    print("TEST: Batch generation (left-padded, as TRL does)")
    print(f"{'='*60}")
    # TRL left-pads; for a single prompt this is trivial but let's replicate
    batch_input = input_ids.repeat(8, 1)  # 8 copies of same prompt
    with torch.no_grad():
        batch_out = model.generate(
            batch_input,
            max_new_tokens=512,
            do_sample=True,
            temperature=1.5,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    prompt_len = input_ids.shape[1]
    for i in range(8):
        comp_ids = batch_out[i, prompt_len:]
        # strip trailing pad/eos
        comp_text = tokenizer.decode(comp_ids, skip_special_tokens=True)
        first5_ids = comp_ids[:5].tolist()
        first5_toks = [tokenizer.decode([t]) for t in first5_ids]
        print(f"\nBatch sample {i}: repr={comp_text!r}")
        print(f"  first5 ids: {first5_ids}")
        print(f"  first5 toks: {first5_toks}")

    print(f"\n{'='*60}")
    print("DONE. If any sample above contains \\boxed{{...}}, direct generation works")
    print("and the bug is in TRL's call path.")
    print("If all samples are garbage (}}=15}}, etc.), the cache fix is broken here too.")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
