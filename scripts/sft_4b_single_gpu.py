#!/usr/bin/env python3
"""Single-GPU 4B LoRA SFT launcher for cryptarithm_guess axis-S experiments.

Adapts scripts/nemotron_sft_notebook_multigpu.py to:
- Single GPU via CUDA_VISIBLE_DEVICES (set externally before launch)
- 4B model (nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16) for SFT; FP8 is inference-only
- LoRA r=32, α=32 (matches submission cap)
- Sequence length 8192
- bf16 + CCE (same patches as multigpu script)
- LR 2e-4, linear decay, warmup 2%
- Batch size 4 (micro), effective >= 16 via grad-accum
- Saves checkpoints to <output-dir>/adapter/
- Evals every 100 steps on held-out val subset
- Early stop on plateau (3 consecutive evals with <0.5pp lift)

Input JSONL format (from cryptarithm_guess_plan/scripts/generate_sft_datasets.py):
  {"id": ..., "prompt": ..., "completion": ..., "answer": ..., "style": ...}

The training format wraps prompt+completion as a chat turn with labels masked
on the prompt side (only completion tokens are trained). We use a simple
flat-tokenization approach identical to the multigpu script: tokens + mask.

CLI shape (run from repo root):
  CUDA_VISIBLE_DEVICES=0 uv run python scripts/sft_4b_single_gpu.py \\
    --train-jsonl cryptarithm_guess_plan/data/sft_S1_default_cot.jsonl \\
    --val-split guess_val \\
    --output-dir cryptarithm_guess_plan/runs/exp-s1/ \\
    --max-steps 400 \\
    --eval-every 100
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path

# ── Constants (mirrors multigpu script) ──────────────────────────────────────
MODEL_ID         = "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16"
LORA_RANK        = 32
LORA_ALPHA       = 32
LORA_DROPOUT     = 0.0
MAX_SEQ_LEN      = 8192
MICRO_BATCH_SIZE = 4
GRAD_ACCUM_STEPS = 4          # effective batch = 4*4 = 16
LEARNING_RATE    = 2e-4
WARMUP_FRACTION  = 0.02       # 2% of steps
MOE_TIE_WEIGHTS  = True
PLATEAU_PATIENCE = 3          # evals with <0.5pp lift before stopping
PLATEAU_MIN_DELTA = 0.005     # 0.5pp

TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "up_proj", "down_proj",
    "in_proj", "out_proj",
    "lm_head",
]

# ── Argument parsing ──────────────────────────────────────────────────────────

def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Single-GPU 4B LoRA SFT for cryptarithm_guess axis-S"
    )
    ap.add_argument(
        "--train-jsonl",
        required=True,
        help="Training JSONL with {prompt, completion, answer} fields",
    )
    ap.add_argument(
        "--val-split",
        default="guess_val",
        choices=["guess_val", "guess_test", "none"],
        help="Val split name from data/splits/guess_splits.json (or 'none' to skip eval)",
    )
    ap.add_argument(
        "--output-dir",
        required=True,
        help="Output directory; adapter saved to <output-dir>/adapter/",
    )
    ap.add_argument(
        "--model-path",
        default=None,
        help=f"Local model path (default: auto-detect; falls back to HF hub: {MODEL_ID})",
    )
    ap.add_argument(
        "--max-steps",
        type=int,
        default=400,
        help="Maximum training steps (default: 400)",
    )
    ap.add_argument(
        "--eval-every",
        type=int,
        default=100,
        help="Eval frequency in steps (default: 100; 0 to disable)",
    )
    ap.add_argument(
        "--lora-rank",
        type=int,
        default=LORA_RANK,
        help=f"LoRA rank (default: {LORA_RANK})",
    )
    ap.add_argument(
        "--lora-alpha",
        type=int,
        default=LORA_ALPHA,
        help=f"LoRA alpha (default: {LORA_ALPHA})",
    )
    ap.add_argument(
        "--lr",
        type=float,
        default=LEARNING_RATE,
        help=f"Peak learning rate (default: {LEARNING_RATE})",
    )
    ap.add_argument(
        "--max-seq-len",
        type=int,
        default=MAX_SEQ_LEN,
        help=f"Max sequence length (default: {MAX_SEQ_LEN})",
    )
    ap.add_argument(
        "--micro-batch",
        type=int,
        default=MICRO_BATCH_SIZE,
        help=f"Per-step micro batch size (default: {MICRO_BATCH_SIZE})",
    )
    ap.add_argument(
        "--grad-accum",
        type=int,
        default=GRAD_ACCUM_STEPS,
        help=f"Gradient accumulation steps (effective batch = micro * accum; default: {GRAD_ACCUM_STEPS})",
    )
    ap.add_argument(
        "--no-early-stop",
        action="store_true",
        help="Disable plateau early stopping",
    )
    ap.add_argument(
        "--gpu-sample-interval",
        type=int,
        default=25,
        help="Log nvidia-smi every N steps",
    )
    return ap.parse_args(argv)


# ── Data loading helpers ──────────────────────────────────────────────────────

def _tokenize_example(
    prompt: str,
    completion: str,
    tokenizer,
    max_seq_len: int,
) -> dict | None:
    """Tokenize (prompt, completion) with mask=0 on prompt tokens, =1 on completion."""
    # Build the full text in a flat format the tokenizer can handle.
    # Prompt ends right before the completion; we'll detect the split by
    # tokenizing both separately.
    prompt_ids   = tokenizer.encode(prompt, add_special_tokens=True)
    combined_ids = tokenizer.encode(
        prompt + completion, add_special_tokens=True
    )
    # Append EOS if not already present
    eos = getattr(tokenizer, "eos_token_id", None)
    if eos and (not combined_ids or combined_ids[-1] != eos):
        combined_ids = combined_ids + [eos]

    if len(combined_ids) > max_seq_len:
        combined_ids = combined_ids[:max_seq_len]

    # Build the mask: 1 for completion tokens, 0 for prompt tokens
    n_prompt = min(len(prompt_ids), len(combined_ids))
    mask = [0] * n_prompt + [1] * (len(combined_ids) - n_prompt)
    mask = mask[:len(combined_ids)]

    # Need at least 1 unmasked token
    if sum(mask) == 0:
        return None

    return {
        "tokens": combined_ids,
        "mask":   mask,
    }


def load_sft_corpus(
    jsonl_path: str,
    tokenizer,
    max_seq_len: int,
) -> list[dict]:
    """Load and tokenize an SFT JSONL into the format expected by the trainer."""
    examples = []
    skipped = 0
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            prompt     = rec.get("prompt", "")
            completion = rec.get("completion", "")
            if not prompt or not completion:
                skipped += 1
                continue
            ex = _tokenize_example(prompt, completion, tokenizer, max_seq_len)
            if ex is None:
                skipped += 1
                continue
            ex["id"] = rec.get("id", "?")
            examples.append(ex)
    return examples, skipped


def load_val_puzzles(val_split: str) -> list[dict]:
    """Load val puzzles from dataset/train.csv using the splits file."""
    repo_root = Path(__file__).resolve().parent.parent
    splits_path = repo_root / "cryptarithm_guess_plan/data/splits/guess_splits.json"
    if not splits_path.exists():
        return []
    splits = json.loads(splits_path.read_text())
    val_ids = set(splits.get(val_split, []))
    if not val_ids:
        return []

    train_csv = repo_root / "dataset/train.csv"
    if not train_csv.exists():
        return []

    import pandas as pd
    df = pd.read_csv(train_csv)
    val_rows = df[df["id"].isin(val_ids)]
    return val_rows.to_dict("records")


# ── GPU helpers ───────────────────────────────────────────────────────────────

def log_gpu_stats(step: int, log_lines: list) -> None:
    try:
        import subprocess
        out = subprocess.check_output(
            ["nvidia-smi",
             "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,power.draw",
             "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        msg = f"[gpu@step{step}] {out.replace(chr(10), ' | ')}"
        print(msg, flush=True)
        log_lines.append(msg)
    except Exception:
        pass


# ── Eval ──────────────────────────────────────────────────────────────────────

def _extract_boxed(text: str) -> str | None:
    """Extract the answer from \\boxed{...}."""
    import re
    m = re.search(r"\\boxed\{([^}]*)\}", text)
    return m.group(1).strip() if m else None


def run_eval(
    model,
    tokenizer,
    val_puzzles: list[dict],
    max_seq_len: int,
    log_lines: list,
    step: int,
    log_fn,
) -> float:
    """Run greedy eval on val puzzles. Returns accuracy (0-1)."""
    import torch
    if not val_puzzles:
        return 0.0

    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for puz in val_puzzles:
            prompt = puz.get("prompt", "")
            gold   = puz.get("answer", "")
            if not prompt or not gold:
                continue

            input_ids = tokenizer.encode(
                prompt,
                return_tensors="pt",
                add_special_tokens=True,
            ).to(next(model.parameters()).device)

            if input_ids.shape[1] >= max_seq_len:
                total += 1
                continue

            out = model.generate(
                input_ids,
                max_new_tokens=min(800, max_seq_len - input_ids.shape[1]),
                do_sample=False,
                temperature=1.0,
                pad_token_id=tokenizer.eos_token_id,
            )
            generated = tokenizer.decode(
                out[0][input_ids.shape[1]:], skip_special_tokens=True
            )
            pred = _extract_boxed(generated)
            match = pred is not None and pred.strip() == gold.strip()
            if match:
                correct += 1
            total += 1
            # Log first boxed prediction per puzzle for debugging
            puz_id = puz.get("id", f"idx{total}")
            log_fn(f"  [pred@{step}] id={puz_id} gold={gold!r} pred={pred!r} boxed_rate={'Y' if pred is not None else 'N'} {'✓' if match else '✗'}")

    model.train()
    acc = correct / total if total > 0 else 0.0
    log_fn(f"  [eval@{step}] correct={correct}/{total} acc={acc:.4f}")
    return acc


# ── Main training entry point ─────────────────────────────────────────────────

def main(argv=None):
    args = parse_args(argv)

    import torch
    from cut_cross_entropy import linear_cross_entropy
    from peft import LoraConfig
    from peft.tuners.lora import Linear as LoraLinear
    from unsloth import FastLanguageModel

    out_dir = Path(args.output_dir)
    adapter_dir = out_dir / "adapter"
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir.mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    log("=== Single-GPU 4B LoRA SFT ===")
    log(f"  model        = {args.model_path or MODEL_ID}")
    log(f"  train_jsonl  = {args.train_jsonl}")
    log(f"  val_split    = {args.val_split}")
    log(f"  output_dir   = {args.output_dir}")
    log(f"  max_steps    = {args.max_steps}")
    log(f"  eval_every   = {args.eval_every}")
    log(f"  lora_rank    = {args.lora_rank}, lora_alpha = {args.lora_alpha}")
    log(f"  lr           = {args.lr}  warmup={WARMUP_FRACTION:.0%}")
    log(f"  micro_batch  = {args.micro_batch}, grad_accum = {args.grad_accum}")
    log(f"  effective_batch = {args.micro_batch * args.grad_accum}")
    log(f"  max_seq_len  = {args.max_seq_len}")
    log(f"  CUDA_VISIBLE_DEVICES = {os.environ.get('CUDA_VISIBLE_DEVICES', '(not set)')}")
    log("")

    # ── Model path ────────────────────────────────────────────────────────
    model_path = args.model_path
    if model_path is None:
        repo_root = Path(__file__).resolve().parent.parent
        candidates = list((repo_root / "models").glob("NVIDIA-Nemotron*4B*BF16*"))
        if candidates:
            model_path = str(candidates[0])
            log(f"Auto-detected local model: {model_path}")
        else:
            model_path = MODEL_ID
            log(f"No local 4B model found; using HF hub: {model_path}")
    log(f"  model_path = {model_path}")

    # ── Load model (single GPU — no device_map needed for 4B) ─────────────
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    log("Loading model + tokenizer ...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path,
        max_seq_length=args.max_seq_len,
        load_in_4bit=False,
        load_in_8bit=False,
        full_finetuning=False,
        trust_remote_code=True,
        unsloth_force_compile=True,
        attn_implementation="eager",
        dtype=torch.bfloat16,
        # Single-GPU: do NOT pass device_map (defaults to single device)
    )
    log("Model loaded.")

    # ── Wrap in LoRA ──────────────────────────────────────────────────────
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_rank,
        target_modules=TARGET_MODULES,
        lora_alpha=args.lora_alpha,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        use_gradient_checkpointing=False,
        random_state=42,
    )
    FastLanguageModel.for_training(model)

    # ── Patch is_fast_path_available (enables Mamba CUDA kernels) ─────────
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

    # ── Manually add lm_head LoRA (Unsloth drops it for MoE) ─────────────
    _causal_lm = model
    while hasattr(_causal_lm, "model"):
        _causal_lm = _causal_lm.model
    _lm_head = _causal_lm.lm_head
    if not isinstance(_lm_head, LoraLinear):
        _cfg = LoraConfig(r=args.lora_rank, lora_alpha=args.lora_alpha, lora_dropout=LORA_DROPOUT)
        model.base_model._create_and_replace(
            _cfg, "default", target=_lm_head,
            target_name="lm_head", parent=_causal_lm,
        )
        log("Manually added LoRA to lm_head")
    else:
        log("lm_head already has LoRA")

    # ── Cast LoRA params to fp32 (base model stays bf16) ─────────────────
    for name, param in model.named_parameters():
        if ".lora_" in name:
            param.data = param.data.to(torch.float32)
    log("LoRA params cast to fp32")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_p   = sum(p.numel() for p in model.parameters())
    log(f"Trainable: {trainable:,} / {total_p:,} params")

    # ── Patch forward with Cut Cross-Entropy (CCE) ────────────────────────
    _base = model
    while hasattr(_base, "model"):
        _base = _base.model

    _original_base_forward = _base.forward

    def _patched_causal_forward(
        input_ids=None, attention_mask=None, labels=None, **kwargs
    ):
        # Inference path (generate): labels is None — delegate to original forward
        if labels is None:
            return _original_base_forward(
                input_ids=input_ids, attention_mask=attention_mask,
                labels=None, **kwargs,
            )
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
        # Fused: base_w + scaling*(lora_B @ lora_A) — one allocation, no intermediate
        torch.cuda.empty_cache()
        lm_weight = torch.addmm(base_w, lora_B, lora_A, alpha=scaling)
        dev = lm_weight.device
        with torch.cuda.device(dev):
            per_token_ce = linear_cross_entropy(
                hidden_states.to(dev), lm_weight, labels.to(dev), reduction="none"
            )
        model._cached_per_token_ce = per_token_ce
        return None

    _base.forward = _patched_causal_forward
    log("Patched CausalLM.forward with CCE")

    # ── MoE weight tying ──────────────────────────────────────────────────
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

    # ── Load tokenized corpus ─────────────────────────────────────────────
    log(f"Tokenizing corpus from {args.train_jsonl} ...")
    t0 = time.monotonic()
    examples, skipped = load_sft_corpus(args.train_jsonl, tokenizer, args.max_seq_len)
    log(
        f"Corpus: {len(examples)} examples "
        f"({skipped} skipped) in {time.monotonic()-t0:.1f}s"
    )

    # Prepare examples in the format the training loop expects
    prepared = []
    for ex in examples:
        tokens = ex["tokens"]
        mask   = ex["mask"]
        if len(tokens) > args.max_seq_len:
            tokens = tokens[:args.max_seq_len]
            mask   = mask[:args.max_seq_len]
        if not any(mask):
            continue
        prepared.append({
            "id":      ex["id"],
            "tokens":  tokens[:-1],
            "targets": tokens[1:],
            "weights": [float(m) for m in mask[1:]],
        })
    log(f"Prepared {len(prepared)} training examples (after length filter)")

    # ── Load val puzzles ──────────────────────────────────────────────────
    val_puzzles = []
    if args.val_split != "none" and args.eval_every > 0:
        val_puzzles = load_val_puzzles(args.val_split)
        log(f"Loaded {len(val_puzzles)} val puzzles from split '{args.val_split}'")

    # ── Training loop ─────────────────────────────────────────────────────
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    device = next(model.parameters()).device
    effective_batch = args.micro_batch * args.grad_accum
    num_steps = args.max_steps
    warmup_steps = max(1, int(num_steps * WARMUP_FRACTION))
    log(f"Training: {num_steps} steps, effective_batch={effective_batch}, "
        f"micro={args.micro_batch}, grad_accum={args.grad_accum}")
    log(f"LR schedule: warmup {warmup_steps} steps then linear decay to 0")

    optimizer = None
    step = 0
    train_start = time.time()
    step_times: list[float] = []
    step_losses: list[float] = []
    peak_gb_per_step: list[float] = []

    # Plateau detection
    eval_accs: list[float] = []
    plateau_count = 0
    best_acc = 0.0

    log_gpu_stats(0, log_lines)

    # Iterate over examples in effective-batch chunks (micro-batch grad accumulation)
    # Cycles endlessly through data (reshuffling each epoch) until num_steps reached.
    eb = effective_batch

    def _cycling_batch_gen():
        idx = list(range(len(prepared)))
        while True:
            random.shuffle(idx)
            for start in range(0, len(idx), eb):
                yield [prepared[i] for i in idx[start: start + eb]]

    for batch in _cycling_batch_gen():
        if step >= num_steps:
            break

        if not batch:
            continue

        step_t0 = time.time()
        n = len(batch)
        n_accum = math.ceil(n / args.micro_batch)
        total_loss_sum   = 0.0
        total_weight_sum = 0.0

        for mb_start in range(0, n, args.micro_batch):
            mb_end  = min(mb_start + args.micro_batch, n)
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
                lr=args.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0,
            )

        # LR schedule: linear warmup then linear decay
        if step < warmup_steps:
            lr_scale = (step + 1) / warmup_steps
        else:
            lr_scale = max(0.0, 1.0 - (step - warmup_steps) / max(1, num_steps - warmup_steps))
        lr = args.lr * lr_scale
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        _tie_grads()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], max_norm=1.0
        )
        optimizer.step()
        optimizer.zero_grad()

        step_wall = time.time() - step_t0
        loss_mean = total_loss_sum / total_weight_sum if total_weight_sum > 0 else 0.0
        peak_gb   = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
        step += 1

        step_times.append(step_wall)
        step_losses.append(loss_mean)
        peak_gb_per_step.append(peak_gb)

        log(
            f"  step {step}/{num_steps}: loss={loss_mean:.6f}  "
            f"grad_norm={grad_norm:.4f}  lr={lr:.2e}  "
            f"step_s={step_wall:.1f}  peak_GB={peak_gb:.2f}"
        )

        if step % args.gpu_sample_interval == 0:
            log_gpu_stats(step, log_lines)

        # ── Eval and plateau check ────────────────────────────────────────
        if args.eval_every > 0 and step % args.eval_every == 0 and val_puzzles:
            acc = run_eval(
                model, tokenizer, val_puzzles, args.max_seq_len, log_lines, step, log
            )
            # Free KV-cache memory from generation before next training step
            gc.collect()
            torch.cuda.empty_cache()
            eval_accs.append(acc)

            # Save checkpoint at each eval
            ckpt_dir = out_dir / f"adapter_step{step}"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(ckpt_dir))
            log(f"  Checkpoint saved: {ckpt_dir}")

            # Plateau detection
            if not args.no_early_stop and len(eval_accs) >= 2:
                improvement = acc - max(eval_accs[:-1])
                if improvement < PLATEAU_MIN_DELTA:
                    plateau_count += 1
                    log(f"  Plateau: improvement={improvement:.4f} < {PLATEAU_MIN_DELTA} "
                        f"(count={plateau_count}/{PLATEAU_PATIENCE})")
                    if plateau_count >= PLATEAU_PATIENCE:
                        log(f"  Early stopping at step {step} after {PLATEAU_PATIENCE} non-improving evals.")
                        break
                else:
                    plateau_count = 0
                    best_acc = max(best_acc, acc)

    # ── Final stats ────────────────────────────────────────────────────────
    total_wall = time.time() - train_start
    steady_times = step_times[2:]
    avg_step_s   = sum(steady_times) / len(steady_times) if steady_times else 0
    tokens_per_step = effective_batch * args.max_seq_len
    tok_per_sec  = tokens_per_step / avg_step_s if avg_step_s > 0 else 0
    peak_vram    = max(peak_gb_per_step) if peak_gb_per_step else 0

    log_gpu_stats(step, log_lines)
    log(f"\n{'='*60}")
    log(f"Training complete")
    log(f"  total wall time : {total_wall/60:.1f} min")
    log(f"  steps           : {step}")
    log(f"  avg step time   : {avg_step_s:.2f}s (excl. first 2 warmup steps)")
    log(f"  throughput      : {tok_per_sec:.0f} tok/s")
    log(f"  final loss      : {step_losses[-1]:.6f}" if step_losses else "  (no steps)")
    log(f"  peak VRAM       : {peak_vram:.2f} GB")
    if eval_accs:
        log(f"  eval accs       : {[f'{a:.4f}' for a in eval_accs]}")
        log(f"  best val acc    : {max(eval_accs):.4f}")
    log(f"{'='*60}")

    # ── Save final adapter ─────────────────────────────────────────────────
    from safetensors.torch import load_file, save_file

    model.save_pretrained(str(adapter_dir))
    st_path = adapter_dir / "adapter_model.safetensors"
    if st_path.exists():
        tensors = load_file(str(st_path))
        renamed = {
            k.replace("base_model.model.lm_head.",
                      "base_model.model.backbone.lm_head."): v
            for k, v in tensors.items()
        }
        save_file(renamed, str(st_path))
    log(f"Final adapter saved to {adapter_dir}")

    # ── Write training logs ────────────────────────────────────────────────
    (out_dir / "training_log.txt").write_text("\n".join(log_lines) + "\n")
    with (out_dir / "step_metrics.jsonl").open("w") as f:
        for i, (t, l, g) in enumerate(
            zip(step_times, step_losses, peak_gb_per_step), 1
        ):
            f.write(
                json.dumps({"step": i, "step_s": round(t, 2),
                            "loss": round(l, 6), "peak_gb": round(g, 2)}) + "\n"
            )
    if eval_accs:
        with (out_dir / "eval_accs.json").open("w") as f:
            json.dump({"eval_accs": eval_accs, "best_acc": max(eval_accs)}, f, indent=2)
    log(f"Logs saved to {out_dir}")


if __name__ == "__main__":
    main()
