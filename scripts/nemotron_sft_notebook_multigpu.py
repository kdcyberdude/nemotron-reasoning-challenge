#!/usr/bin/env python3
"""
Multi-GPU port of community_code_notebooks/end-to-end-finetuning-for-lb-0-85.ipynb.

Exactly replicates the notebook's training logic on our 6-GPU (or 3x5090) rig:
  - Same HPs: LORA_RANK=32, LORA_ALPHA=32, BATCH_SIZE=32, MICRO_BATCH=4, LR=2e-4 linear decay
  - Same patches: is_fast_path_available=True, CCE forward, LoRA fp32, MoE weight tying
  - Multi-GPU adaptation: device_map=sequential + heterogeneous caps (vs single GPU in notebook)

Usage (6 GPU):
  export CUDA_VISIBLE_DEVICES=2,3,5,0,1,4 CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1
  .venv/bin/python scripts/nemotron_sft_notebook_multigpu.py \
    --corpus-jsonl /path/to/corpus_preprocessed.jsonl \
    --output-dir runs/notebook-6gpu-YYYYMMDD \
    --config 6gpu

Usage (3x5090):
  export CUDA_VISIBLE_DEVICES=0,1,4 CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1
  .venv/bin/python scripts/nemotron_sft_notebook_multigpu.py \
    --corpus-jsonl /path/to/corpus_preprocessed.jsonl \
    --output-dir runs/notebook-3x5090-YYYYMMDD \
    --config 3x5090
"""

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
from cut_cross_entropy import linear_cross_entropy
from peft import LoraConfig
from peft.tuners.lora import Linear as LoraLinear
from unsloth import FastLanguageModel

# ── Shared config (mirrors notebook exactly) ────────────────────────────────
LORA_RANK       = 32
LORA_ALPHA      = 32
LORA_DROPOUT    = 0.0
MAX_SEQ_LEN     = 8192
NUM_STEPS       = 1000
BATCH_SIZE      = 32
MICRO_BATCH_SIZE = 4
LEARNING_RATE   = 2e-4
MOE_TIE_WEIGHTS = True
SHUFFLE_DATASET = False

TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "up_proj", "down_proj",
    "in_proj", "out_proj",
    "lm_head",
]

# ── Multi-GPU configs ────────────────────────────────────────────────────────
GPU_CONFIGS = {
    "6gpu": {
        "cuda_visible": "2,3,5,0,1,4",
        "max_memory_gib": "10,10,10,13,13,13",
        "desc": "6-GPU (3×5090 + 3×4090), heterogeneous caps, lm_head→5090",
    },
    "3x5090": {
        "cuda_visible": "0,1,4",
        "max_memory_gib": "21,21,21",
        "desc": "3×RTX 5090 only, equal caps",
    },
}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=None,
                    help="Local model path (default: auto-detect from models/)")
    ap.add_argument("--corpus-jsonl", required=True,
                    help="Preprocessed corpus JSONL (tokens+mask per line)")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--config", choices=["6gpu", "3x5090"], default="6gpu")
    ap.add_argument("--num-steps", type=int, default=NUM_STEPS)
    ap.add_argument("--gpu-sample-interval", type=int, default=10,
                    help="Log nvidia-smi every N steps")
    return ap.parse_args()


def build_max_memory(gib_str: str) -> dict:
    """Convert '10,10,10,13,13,13' to {0: '10GiB', 1: '10GiB', ...}"""
    parts = [int(x) for x in gib_str.split(",")]
    return {i: f"{g}GiB" for i, g in enumerate(parts)}


def load_corpus(jsonl_path: str, max_seq_len: int) -> list[dict]:
    examples = []
    with open(jsonl_path) as f:
        for line in f:
            rec = json.loads(line.strip())
            tokens = rec["tokens"]
            mask   = rec.get("mask", [1] * len(tokens))
            if len(tokens) > max_seq_len:
                tokens = tokens[:max_seq_len]
                mask   = mask[:max_seq_len]
            if not any(mask):
                continue
            examples.append({
                "problem_id": rec.get("problem_id", "?"),
                "tokens":  tokens[:-1],
                "targets": tokens[1:],
                "weights": [float(m) for m in mask[1:]],
            })
    return examples


def log_gpu_stats(step: int, log_lines: list[str]) -> None:
    try:
        import subprocess
        out = subprocess.check_output(
            ["nvidia-smi",
             "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,power.draw",
             "--format=csv,noheader,nounits"],
            text=True
        ).strip()
        msg = f"[gpu@step{step}] {out.replace(chr(10), ' | ')}"
        print(msg, flush=True)
        log_lines.append(msg)
    except Exception:
        pass


def main():
    args = parse_args()
    cfg  = GPU_CONFIGS[args.config]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    log(f"=== Notebook multi-GPU training | config={args.config} ===")
    log(f"    {cfg['desc']}")
    log(f"    CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES','(not set)')}")

    # ── Model path ────────────────────────────────────────────────────
    model_path = args.model_path
    if model_path is None:
        root = Path(__file__).parent.parent
        candidates = list((root / "models").glob("NVIDIA-Nemotron*BF16"))
        assert candidates, "No model found under models/; pass --model-path"
        model_path = str(candidates[0])
    log(f"    model_path={model_path}")

    # ── Load corpus ────────────────────────────────────────────────────
    examples = load_corpus(args.corpus_jsonl, MAX_SEQ_LEN)
    total_tokens   = sum(len(e["tokens"]) for e in examples)
    total_unmasked = sum(sum(e["weights"]) for e in examples)
    log(f"Corpus: {len(examples)} examples, {total_tokens:,} tokens "
        f"({total_unmasked:,.0f} unmasked)")

    # ── Load model (multi-GPU via device_map) ─────────────────────────
    gc.collect()
    torch.cuda.empty_cache()

    max_memory = build_max_memory(cfg["max_memory_gib"])
    log(f"Loading model with max_memory={max_memory}")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path,
        max_seq_length=MAX_SEQ_LEN,
        load_in_4bit=False,
        load_in_8bit=False,
        full_finetuning=False,
        trust_remote_code=True,
        unsloth_force_compile=True,
        attn_implementation="eager",
        dtype=torch.bfloat16,
        device_map="sequential",
        max_memory=max_memory,
    )

    # ── Wrap in LoRA ──────────────────────────────────────────────────
    model = FastLanguageModel.get_peft_model(
        model,
        r=LORA_RANK,
        target_modules=TARGET_MODULES,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )
    FastLanguageModel.for_training(model)

    # ── Patch is_fast_path_available (enables Mamba CUDA kernels) ─────
    # On a single-GPU run the notebook enables this directly.
    # On multi-GPU with device_map=sequential each layer runs on exactly one
    # GPU at a time, so cross-device Triton issues don't apply → safe to enable.
    nemotron_mod = None
    for _name, _m in sys.modules.items():
        if "modeling_nemotron_h" in _name and hasattr(_m, "is_fast_path_available"):
            nemotron_mod = _m
            break
    if nemotron_mod is not None:
        log(f"is_fast_path_available was: {nemotron_mod.is_fast_path_available}")
        nemotron_mod.is_fast_path_available = True
        log("Patched is_fast_path_available = True")
    else:
        log("WARNING: could not find modeling_nemotron_h module to patch")

    # ── Manually add lm_head LoRA (Unsloth drops it for MoE) ─────────
    _causal_lm = model
    while hasattr(_causal_lm, "model"):
        _causal_lm = _causal_lm.model
    _lm_head = _causal_lm.lm_head
    if not isinstance(_lm_head, LoraLinear):
        _cfg = LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT)
        model.base_model._create_and_replace(
            _cfg, "default", target=_lm_head,
            target_name="lm_head", parent=_causal_lm,
        )
        log("Manually added LoRA to lm_head")
    else:
        log("lm_head already has LoRA")

    # ── Cast LoRA params to fp32 (base model stays bf16) ─────────────
    for name, param in model.named_parameters():
        if ".lora_" in name:
            param.data = param.data.to(torch.float32)
    log("LoRA params cast to fp32")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    log(f"Trainable: {trainable:,} / {total:,} params")

    # ── Patch forward with Cut Cross-Entropy (CCE) ────────────────────
    # Must route through lm_head shard's device for Triton kernel alignment.
    _base = model
    while hasattr(_base, "model"):
        _base = _base.model

    def _patched_causal_forward(
        input_ids=None, attention_mask=None, labels=None, **kwargs
    ):
        backbone_out = _base.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **{k: v for k, v in kwargs.items()
               if k in ("position_ids", "past_key_values", "use_cache")},
        )
        hidden_states = backbone_out[0]
        lm_head = _base.lm_head
        base_w  = lm_head.base_layer.weight
        lora_A  = lm_head.lora_A["default"].weight
        lora_B  = lm_head.lora_B["default"].weight
        scaling = lm_head.scaling["default"]
        lm_weight = base_w + scaling * lora_B @ lora_A
        dev = lm_weight.device
        with torch.cuda.device(dev):
            per_token_ce = linear_cross_entropy(
                hidden_states.to(dev), lm_weight, labels.to(dev), reduction="none"
            )
        model._cached_per_token_ce = per_token_ce
        return None  # loss computed externally

    _base.forward = _patched_causal_forward
    log("Patched CausalLM.forward with CCE")

    # ── MoE weight tying (Tinker-style) ──────────────────────────────
    moe_tied_params: list[torch.Tensor] = []
    if MOE_TIE_WEIGHTS:
        w1_names = ("gate_up_proj", "up_proj", "gate_proj", ".w1.")
        w2_names = ("down_proj", ".w2.")
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if ".experts." not in name or ".lora_" not in name:
                continue
            is_w1 = any(p in name for p in w1_names)
            is_w2 = any(p in name for p in w2_names)
            is_A  = ".lora_A." in name
            is_B  = ".lora_B." in name
            if not ((is_w1 and is_A) or (is_w2 and is_B)):
                continue
            if param.dim() < 2 or param.shape[0] <= 1:
                continue
            moe_tied_params.append(param)

        def _tie_init() -> None:
            with torch.no_grad():
                for p in moe_tied_params:
                    mean = p.data.mean(dim=0, keepdim=True)
                    p.data.copy_(mean.expand_as(p.data))

        def _tie_grads() -> None:
            with torch.no_grad():
                for p in moe_tied_params:
                    if p.grad is None:
                        continue
                    grad_sum = p.grad.sum(dim=0, keepdim=True)
                    p.grad.copy_(grad_sum.expand_as(p.grad))

        log(f"MoE weight tying: {len(moe_tied_params)} params")
        _tie_init()
    else:
        def _tie_grads() -> None:
            pass

    # ── Training loop (exact replica of notebook) ─────────────────────
    gc.collect()
    torch.cuda.empty_cache()

    device = next(model.parameters()).device

    indices = list(range(len(examples)))
    # SHUFFLE_DATASET=False: keep corpus order (same as notebook default)

    max_steps  = len(examples) // BATCH_SIZE
    num_steps  = min(args.num_steps, max_steps)
    if num_steps < args.num_steps:
        log(f"WARNING: clamped NUM_STEPS {args.num_steps}→{num_steps} "
            f"({len(examples)} examples // {BATCH_SIZE} batch)")

    log(f"Training: {num_steps} steps, batch={BATCH_SIZE}, micro={MICRO_BATCH_SIZE}, "
        f"lr={LEARNING_RATE} (linear decay)")

    optimizer = None
    step = 0
    train_start = time.time()

    # Per-step stats for final summary
    step_times: list[float] = []
    step_losses: list[float] = []
    peak_gb_per_step: list[float] = []

    log_gpu_stats(0, log_lines)

    for batch_start in range(0, len(indices), BATCH_SIZE):
        if step >= num_steps:
            break

        batch_indices = indices[batch_start: batch_start + BATCH_SIZE]
        batch = [examples[i] for i in batch_indices]

        n       = len(batch)
        n_accum = math.ceil(n / MICRO_BATCH_SIZE)
        total_loss_sum   = 0.0
        total_weight_sum = 0.0
        step_t0 = time.time()

        for mb_start in range(0, n, MICRO_BATCH_SIZE):
            mb_end  = min(mb_start + MICRO_BATCH_SIZE, n)
            mb_toks = [batch[i]["tokens"]  for i in range(mb_start, mb_end)]
            mb_tgts = [batch[i]["targets"] for i in range(mb_start, mb_end)]
            mb_wts  = [batch[i]["weights"] for i in range(mb_start, mb_end)]

            n_micro = len(mb_toks)
            max_len = max(len(t) for t in mb_toks)

            padded_input   = torch.zeros(n_micro, max_len, dtype=torch.long,    device=device)
            padded_targets = torch.zeros(n_micro, max_len, dtype=torch.long,    device=device)
            padded_weights = torch.zeros(n_micro, max_len, dtype=torch.float32, device=device)
            attn_mask      = torch.zeros(n_micro, max_len, dtype=torch.long,    device=device)

            for i in range(n_micro):
                sl = len(mb_toks[i])
                padded_input[i,   :sl] = torch.tensor(mb_toks[i], dtype=torch.long)
                padded_targets[i, :sl] = torch.tensor(mb_tgts[i], dtype=torch.long)
                padded_weights[i, :sl] = torch.tensor(mb_wts[i],  dtype=torch.float32)
                attn_mask[i,      :sl] = 1

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                model(input_ids=padded_input, attention_mask=attn_mask,
                      labels=padded_targets, use_cache=False)
                per_token_ce  = model._cached_per_token_ce
                pw_aligned    = padded_weights.to(per_token_ce.device)
                weighted_loss = per_token_ce * pw_aligned
                weight_sum_t  = pw_aligned.sum()
                loss_sum_t    = weighted_loss.sum()
                loss = loss_sum_t / weight_sum_t if weight_sum_t > 0 else loss_sum_t * 0.0

            (loss / n_accum).backward()
            total_loss_sum   += loss_sum_t.item()
            total_weight_sum += weight_sum_t.item()
            del loss, per_token_ce, weighted_loss

        if optimizer is None:
            optimizer = torch.optim.AdamW(
                [p for p in model.parameters() if p.requires_grad],
                lr=LEARNING_RATE, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0,
            )

        # Linear LR decay (exact notebook formula)
        lr = LEARNING_RATE * (1 - step / num_steps)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        _tie_grads()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], max_norm=1e9
        )
        optimizer.step()
        optimizer.zero_grad()

        step_wall = time.time() - step_t0
        loss_mean = total_loss_sum / total_weight_sum if total_weight_sum > 0 else 0.0
        peak_gb   = torch.cuda.max_memory_allocated() / 1e9
        step += 1

        step_times.append(step_wall)
        step_losses.append(loss_mean)
        peak_gb_per_step.append(peak_gb)

        log(f"  step {step}/{num_steps}: loss={loss_mean:.6f}  "
            f"grad_norm={grad_norm:.4f}  lr={lr:.2e}  "
            f"step_s={step_wall:.1f}  peak_GB={peak_gb:.2f}")

        if step % args.gpu_sample_interval == 0:
            log_gpu_stats(step, log_lines)

    # ── Final stats ────────────────────────────────────────────────────
    total_wall = time.time() - train_start
    steady_times = step_times[2:]  # skip first 2 (Triton warmup)
    avg_step_s   = sum(steady_times) / len(steady_times) if steady_times else 0
    tokens_per_step = BATCH_SIZE * MAX_SEQ_LEN
    tok_per_sec  = tokens_per_step / avg_step_s if avg_step_s > 0 else 0
    peak_vram    = max(peak_gb_per_step) if peak_gb_per_step else 0
    avg_vram     = sum(peak_gb_per_step) / len(peak_gb_per_step) if peak_gb_per_step else 0

    log_gpu_stats(step, log_lines)
    log(f"\n{'='*60}")
    log(f"Training complete — {args.config}")
    log(f"  total wall time : {total_wall/60:.1f} min")
    log(f"  steps           : {step}")
    log(f"  avg step time   : {avg_step_s:.2f} s  (excl. first 2 warmup steps)")
    log(f"  throughput      : {tok_per_sec:.0f} tok/s  (batch={BATCH_SIZE} × seq={MAX_SEQ_LEN})")
    log(f"  final loss      : {step_losses[-1]:.6f}")
    log(f"  peak VRAM       : {peak_vram:.2f} GB")
    log(f"  avg VRAM/step   : {avg_vram:.2f} GB")
    log(f"{'='*60}")

    # ── Save adapter ───────────────────────────────────────────────────
    from safetensors.torch import load_file, save_file

    model.save_pretrained(str(out_dir))
    st_path = out_dir / "adapter_model.safetensors"
    if st_path.exists():
        tensors = load_file(str(st_path))
        renamed = {
            k.replace("base_model.model.lm_head.",
                      "base_model.model.backbone.lm_head."): v
            for k, v in tensors.items()
        }
        save_file(renamed, str(st_path))
    log(f"Adapter saved to {out_dir}")

    # ── Write training log ─────────────────────────────────────────────
    with open(out_dir / "training_log.txt", "w") as f:
        f.write("\n".join(log_lines) + "\n")
    with open(out_dir / "step_metrics.jsonl", "w") as f:
        for i, (t, l, g) in enumerate(zip(step_times, step_losses, peak_gb_per_step), 1):
            f.write(json.dumps({"step": i, "step_s": round(t, 2),
                                "loss": round(l, 6), "peak_gb": round(g, 2)}) + "\n")
    log(f"Logs saved to {out_dir}/training_log.txt  and  step_metrics.jsonl")


if __name__ == "__main__":
    main()
