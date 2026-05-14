#!/usr/bin/env python3
"""
Multi-GPU (single-process) Nemotron-3-Nano-30B-A3B LoRA SFT with device_map sharding.

- bf16 base weights (no 4-bit) to match Kaggle scoring intent.
- device_map=\"balanced\" + optional **per-GPU** `max_memory` via `--max-memory-gib-by-index`
  (comma list, one GiB cap per **visible** CUDA index) so 5090s can use more headroom than 4090s during LoRA inject.
- Default **device_map=balanced** in argparse; for **mixed 5090+4090** prefer **`sequential`**
  so Accelerate fills GPUs in index order — **`balanced` often leaves 4090s idle** when
  `max_memory` on small GPUs is below the size of the next unsplit module (layers pile on one 5090).
- **`--attn`** defaults to **sdpa** (better FLOPs + lower activation VRAM than **eager**).
- Batch sizes: **`--batch-size`** / **`--micro-batch-size`** (global default 1 each).

Run on Linux with NVIDIA drivers + env from scripts/setup_train_env_uv.sh.

Smoke (no model load, no CUDA required):
  NEMOTRON_SMOKE=1 python scripts/nemotron_sft_multigpu_balanced.py

Full train (6 GPUs, heterogeneous — **sequential** + **sdpa** recommended):
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 python scripts/nemotron_sft_multigpu_balanced.py \\
    --model-path /path/to/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 \\
    --corpus-jsonl /path/to/corpus_preprocessed.jsonl \\
    --output-dir ./adapter_out \\
    --device-map sequential \\
    --attn sdpa \\
    --max-memory-gib-by-index 30,30,22,22,30,22 \\
    --simple-hf-loss
"""

from __future__ import annotations

import os

# Unsloth gradient-checkpointing patch errors on some PYTORCH_CUDA_ALLOC_CONF values and
# may fail buffer init across GPUs; clear before importing torch/CUDA.
os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
# Second GPU buffer tuple in unsloth_zoo GC init; keep off under tight heterogeneous max_memory.
os.environ.setdefault("UNSLOTH_DISABLE_DOUBLE_BUFFER", "1")

import argparse
import csv
import gc
import json
import math
import random
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, Literal

import torch

# Kaggle notebook parity defaults (override via RuntimeCfg / CLI)
_DEFAULT_BATCH_SIZE = 1
_DEFAULT_MICRO_BATCH_SIZE = 1
_DEFAULT_LORA_RANK = 32
_DEFAULT_LORA_ALPHA = 32
_DEFAULT_LORA_DROPOUT = 0.0
MAX_SEQ_LEN = 8192
NUM_STEPS = 1000
_DEFAULT_LR = 2e-4
MOE_TIE_WEIGHTS = True
SHUFFLE_DATASET = False

_DEFAULT_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "up_proj",
    "down_proj",
    "in_proj",
    "out_proj",
    "lm_head",
]
# NEMOTRON_TARGET_MODULES env (comma-separated) overrides for emergency fallback
# when lm_head LoRA can't fit (MAX_SEQ=16000 on a 24 GB card).
_env_targets = os.environ.get("NEMOTRON_TARGET_MODULES", "").strip()
TARGET_MODULES = (
    [t.strip() for t in _env_targets.split(",") if t.strip()]
    if _env_targets
    else list(_DEFAULT_TARGET_MODULES)
)


@dataclass
class RuntimeCfg:
    model_path: str
    corpus_jsonl: str
    output_dir: str
    num_steps: int
    max_seq_len: int
    cap_gib_per_gpu: float | None
    max_memory_gib_list: list[float] | None
    cpu_offload_in_max_memory: bool
    device_map: str
    metrics_csv: str | None
    gpu_metrics_csv: str | None
    gpu_sample_interval_s: float
    max_wall_seconds: float | None
    cycle_training: bool
    unsloth_force_compile: bool = False
    simple_hf_loss: bool = False
    gradient_checkpointing: Literal["unsloth", "hf", "none"] = "hf"
    attn_implementation: Literal["eager", "sdpa", "flash_attention_2"] = "sdpa"
    batch_size: int = _DEFAULT_BATCH_SIZE
    micro_batch_size: int = _DEFAULT_MICRO_BATCH_SIZE
    allow_tf32: bool = True
    lora_r: int = _DEFAULT_LORA_RANK
    lora_alpha: int = _DEFAULT_LORA_ALPHA
    lora_dropout: float = _DEFAULT_LORA_DROPOUT
    learning_rate: float = _DEFAULT_LR
    lr_scheduler: Literal["constant", "linear", "cosine", "auto"] = "auto"
    warmup_steps: int = 0
    weight_decay: float = 0.0
    beta1: float = 0.9
    beta2: float = 0.95
    optimizer: Literal["adamw8bit", "adamw_fp32"] = "adamw8bit"


def _load_examples(path: str, max_seq_len: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with open(path) as f:
        for line in f:
            rec = json.loads(line.strip())
            tokens = rec["tokens"]
            mask = rec["mask"]
            if len(tokens) > max_seq_len:
                tokens = tokens[:max_seq_len]
                mask = mask[:max_seq_len]
            if not any(mask):
                continue
            out.append(
                {
                    "problem_id": rec.get("problem_id", ""),
                    "tokens": tokens[:-1],
                    "targets": tokens[1:],
                    "weights": [float(m) for m in mask[1:]],
                }
            )
    return out


def _patch_mamba_fast_path() -> None:
    nemotron_mod = None
    for _name, mod in sys.modules.items():
        if "modeling_nemotron_h" in _name and hasattr(mod, "is_fast_path_available"):
            nemotron_mod = mod
            break
    if nemotron_mod is None:
        raise RuntimeError("modeling_nemotron_h not found after model import")
    nemotron_mod.is_fast_path_available = True  # type: ignore[attr-defined]


def _add_lm_head_lora(model, lora_cfg) -> None:
    from peft.tuners.lora import Linear as LoraLinear

    _causal_lm = model
    while hasattr(_causal_lm, "model"):
        _causal_lm = _causal_lm.model
    if isinstance(_causal_lm.lm_head, LoraLinear):
        return
    model.base_model._create_and_replace(
        lora_cfg,
        "default",
        target=_causal_lm.lm_head,
        target_name="lm_head",
        parent=_causal_lm,
    )


def _patch_forward_cce(model: torch.nn.Module) -> None:
    from cut_cross_entropy import linear_cross_entropy
    from peft.tuners.lora import Linear as LoraLinear

    _base = model
    while hasattr(_base, "model"):
        _base = _base.model

    _has_lmhead_lora = isinstance(_base.lm_head, LoraLinear)

    def _patched_causal_forward(
        input_ids=None, attention_mask=None, labels=None, **kwargs
    ):
        backbone_out = _base.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **{
                k: v
                for k, v in kwargs.items()
                if k in ("position_ids", "past_key_values", "use_cache")
            },
        )
        hidden_states = backbone_out[0]
        lm_head = _base.lm_head
        if _has_lmhead_lora:
            base_w = lm_head.base_layer.weight
            dev = base_w.device
            lora_A = lm_head.lora_A["default"].weight
            lora_B = lm_head.lora_B["default"].weight
            scaling = lm_head.scaling["default"]
            # CCE Triton kernel rejects mixed dtypes; collapse LoRA delta into bf16 weight.
            delta = (scaling * (lora_B.to(base_w.dtype) @ lora_A.to(base_w.dtype)))
            lm_weight = (base_w + delta).contiguous()
        else:
            lm_weight = lm_head.weight
            dev = lm_weight.device
        if hidden_states.device != dev:
            hidden_states = hidden_states.to(dev)
        hidden_states = hidden_states.to(lm_weight.dtype).contiguous()
        if labels is not None:
            if labels.device != dev:
                labels = labels.to(dev)
            labels = labels.contiguous()
            # Triton kernels launch on torch.cuda.current_device(); without an
            # explicit device context the launch stream may point at cuda:0 while
            # the tensors live on the lm_head shard (cuda:5), giving the cryptic
            # "Pointer argument (at 0) cannot be accessed from Triton (cpu tensor?)".
            with torch.cuda.device(dev):
                per_token_ce = linear_cross_entropy(
                    hidden_states, lm_weight, labels, reduction="none"
                )
            loss = per_token_ce.mean()
        else:
            per_token_ce = None
            loss = None
        model._cached_per_token_ce = per_token_ce  # type: ignore[attr-defined]
        return loss

    _base.forward = _patched_causal_forward  # type: ignore[method-assign]


def _moe_tie_helpers(model: torch.nn.Module, enabled: bool):
    if not enabled:

        def _noop():
            return

        return _noop

    moe_tied_params: list[torch.Tensor] = []
    w1 = ("gate_up_proj", "up_proj", "gate_proj", ".w1.")
    w2 = ("down_proj", ".w2.")
    for _name, param in model.named_parameters():
        if not param.requires_grad or ".experts." not in _name or ".lora_" not in _name:
            continue
        is_w1 = any(p in _name for p in w1)
        is_w2 = any(p in _name for p in w2)
        is_A = ".lora_A." in _name
        is_B = ".lora_B." in _name
        if ((is_w1 and is_A) or (is_w2 and is_B)) and param.dim() >= 2 and param.shape[0] > 1:
            moe_tied_params.append(param)

    def _init_tie():
        with torch.no_grad():
            for p in moe_tied_params:
                m = p.data.mean(dim=0, keepdim=True)
                p.data.copy_(m.expand_as(p.data))

    def _tie_grads():
        with torch.no_grad():
            for p in moe_tied_params:
                if p.grad is None:
                    continue
                g = p.grad.sum(dim=0, keepdim=True)
                p.grad.copy_(g.expand_as(p.grad))

    if moe_tied_params:
        _init_tie()
    return _tie_grads


def _param_bytes_by_device(model: torch.nn.Module) -> dict[str, int]:
    """Sum parameter storage bytes per device string (e.g. cuda:0, cpu)."""
    out: dict[str, int] = {}
    for p in model.parameters():
        if not p.is_meta:
            k = str(p.device)
            out[k] = out.get(k, 0) + p.numel() * p.element_size()
    return out


def _print_sharding_report(model: torch.nn.Module) -> None:
    """Log where weights live — catches '4090s idle' mis-sharding early."""
    by_dev = _param_bytes_by_device(model)
    print("parameter_bytes_by_device:", flush=True)
    for k in sorted(by_dev.keys(), key=lambda x: (x != "cpu", x)):
        print(f"  {k}: {by_dev[k] / 1e9:.3f} GB", flush=True)
    n = torch.cuda.device_count()
    if n <= 1:
        return
    idle = [i for i in range(n) if by_dev.get(f"cuda:{i}", 0) == 0]
    if idle:
        print(
            f"WARNING: no parameters on cuda:{idle} — idle GPUs. "
            f"Try --device-map sequential and/or raise --max-memory-gib-by-index on smaller cards.",
            flush=True,
        )


def _input_device(model: torch.nn.Module) -> torch.device:
    """Place input_ids on the same device as embedding / first parameter."""
    emb = model.get_input_embeddings()
    if emb is not None:
        return emb.weight.device
    return next(model.parameters()).device


def _peak_mem_gib_all_devices() -> float:
    m = 0.0
    for d in range(torch.cuda.device_count()):
        m = max(m, torch.cuda.max_memory_allocated(d) / 1e9)
    return m


def _append_csv_row(path: str, fieldnames: list[str], row: dict[str, Any]) -> None:
    d = os.path.dirname(os.path.abspath(path))
    if d:
        os.makedirs(d, exist_ok=True)
    exists = os.path.isfile(path) and os.path.getsize(path) > 0
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            w.writeheader()
        w.writerow(row)


def _start_gpu_csv_logger(path: str, interval_s: float) -> tuple[threading.Event, threading.Thread]:
    stop = threading.Event()
    first = True

    def _loop() -> None:
        nonlocal first
        while not stop.is_set():
            try:
                out = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=20,
                )
                ts = time.time()
                with open(path, "a", newline="") as f:
                    w = csv.writer(f)
                    if first:
                        w.writerow(
                            [
                                "unix_ts",
                                "nvsmi_ts",
                                "gpu_index",
                                "util_pct",
                                "mem_used_mib",
                                "mem_total_mib",
                            ]
                        )
                        first = False
                    for line in out.strip().splitlines():
                        parts = [p.strip() for p in line.split(",")]
                        if len(parts) >= 5:
                            w.writerow([ts, parts[0], parts[1], parts[2], parts[3], parts[4]])
            except Exception as e:
                print(f"gpu_metrics_csv: {e}", flush=True)
            stop.wait(interval_s)

    th = threading.Thread(target=_loop, daemon=True)
    th.start()
    return stop, th


def _parse_max_memory_gib_list(s: str | None) -> list[float] | None:
    if s is None or not str(s).strip():
        return None
    parts = [p.strip() for p in str(s).split(",") if p.strip()]
    if not parts:
        return None
    return [float(p) for p in parts]


def _max_memory_dict(cfg: RuntimeCfg) -> dict[str | int, str] | None:
    """HF accelerate max_memory: per visible GPU index + optional CPU budget."""
    n = torch.cuda.device_count()
    m: dict[str | int, str] | None = None
    if cfg.max_memory_gib_list is not None:
        if len(cfg.max_memory_gib_list) != n:
            raise ValueError(
                f"--max-memory-gib-by-index expects {n} values (visible GPUs), "
                f"got {len(cfg.max_memory_gib_list)}: {cfg.max_memory_gib_list!r}"
            )
        m = {i: f"{int(g)}GiB" for i, g in enumerate(cfg.max_memory_gib_list)}
    elif cfg.cap_gib_per_gpu is not None and cfg.cap_gib_per_gpu > 0:
        m = {i: f"{int(cfg.cap_gib_per_gpu)}GiB" for i in range(n)}
    if m is None:
        return None
    if cfg.cpu_offload_in_max_memory:
        m["cpu"] = "512GiB"
    else:
        # Staging RAM for MoE + device_map loads (HF may briefly use CPU). Too small triggers disk offload
        # without offload_folder; omitting cpu breaks MoE load (ValueError) then allocator warmup OOMs.
        m["cpu"] = "256GiB"
    return m


def train(cfg: RuntimeCfg) -> None:
    from unsloth import FastLanguageModel
    from peft import LoraConfig

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for this training script")

    if cfg.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    for d in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(d)

    gpu_stop: threading.Event | None = None
    if cfg.gpu_metrics_csv:
        gpu_stop, _gpu_th = _start_gpu_csv_logger(cfg.gpu_metrics_csv, cfg.gpu_sample_interval_s)

    t_run0 = time.time()
    max_memory = _max_memory_dict(cfg)
    if max_memory is not None:
        print(f"max_memory: {max_memory}", flush=True)
    print(
        f"device_map={cfg.device_map!r} attn_implementation={cfg.attn_implementation!r} "
        f"batch_size={cfg.batch_size} micro_batch_size={cfg.micro_batch_size}",
        flush=True,
    )

    n_visible = torch.cuda.device_count()
    _mamba_cfg_bak: str | None = None
    _mamba_cfg_path: str | None = None
    if n_visible > 1:
        # Unsloth forwards a single Auto `config=` internally; passing our own config duplicates kwargs.
        # mamba-ssm + hf_device_map can hit MmBackward meta/cuda; disable kernels via on-disk config during load only (restored in finally).
        _mamba_cfg_path = os.path.join(cfg.model_path, "config.json")
        _mamba_cfg_bak = _mamba_cfg_path + ".bak_mamba_kernels"
        if os.path.isfile(_mamba_cfg_path):
            shutil.copy2(_mamba_cfg_path, _mamba_cfg_bak)
            with open(_mamba_cfg_path) as f:
                cj = json.load(f)
            cj["use_mamba_kernels"] = False
            with open(_mamba_cfg_path, "w") as f:
                json.dump(cj, f, indent=2)
            print(
                "multi-GPU: set use_mamba_kernels=false in model config.json (backup .bak_mamba_kernels).",
                flush=True,
            )

    os.makedirs(cfg.output_dir, exist_ok=True)
    offload_dir = os.path.join(cfg.output_dir, "_hf_weight_offload")
    os.makedirs(offload_dir, exist_ok=True)

    load_kw = dict(
        model_name=cfg.model_path,
        max_seq_length=cfg.max_seq_len,
        load_in_4bit=False,
        load_in_8bit=False,
        full_finetuning=False,
        trust_remote_code=True,
        unsloth_force_compile=cfg.unsloth_force_compile,
        attn_implementation=cfg.attn_implementation,
        dtype=torch.bfloat16,
        device_map=cfg.device_map,
        max_memory=max_memory,
        # True (HF default with device_map) leaves meta placeholders + CPU offload shards;
        # Mamba backward then errors (MmBackward expected meta, got cuda).
        low_cpu_mem_usage=False,
        offload_folder=offload_dir,
    )

    def _restore_mamba_config() -> None:
        if (
            n_visible > 1
            and _mamba_cfg_bak
            and _mamba_cfg_path
            and os.path.isfile(_mamba_cfg_bak)
        ):
            shutil.copy2(_mamba_cfg_bak, _mamba_cfg_path)
            os.remove(_mamba_cfg_bak)
            print("Restored model config.json from .bak_mamba_kernels", flush=True)

    try:
        try:
            model, _tok = FastLanguageModel.from_pretrained(**load_kw)
        except Exception as e:
            if cfg.attn_implementation != "eager":
                print(
                    f"from_pretrained failed with attn={cfg.attn_implementation!r} ({e}); retrying eager.",
                    flush=True,
                )
                load_kw["attn_implementation"] = "eager"
                model, _tok = FastLanguageModel.from_pretrained(**load_kw)
            else:
                raise
    finally:
        _restore_mamba_config()
    _print_sharding_report(model)
    gc.collect()
    for d in range(torch.cuda.device_count()):
        torch.cuda.empty_cache()

    gc_mode = cfg.gradient_checkpointing
    if gc_mode == "none":
        use_gc: bool | str = False
        print("gradient_checkpointing=none: no checkpointing (higher VRAM, may fix Mamba+meta backward).", flush=True)
    elif gc_mode == "hf":
        use_gc = True
        print(
            "gradient_checkpointing=hf: standard HF checkpointing (no unsloth_zoo GPU buffer pool).",
            flush=True,
        )
    else:
        use_gc = "unsloth"
    model = FastLanguageModel.get_peft_model(
        model,
        r=cfg.lora_r,
        target_modules=TARGET_MODULES,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        use_gradient_checkpointing=use_gc,
        random_state=42,
    )
    FastLanguageModel.for_training(model)
    model.enable_input_require_grads()
    byd = _param_bytes_by_device(model)
    print("parameter_bytes_by_device (after LoRA / for_training):", flush=True)
    for k in sorted(byd.keys(), key=lambda x: (x != "cpu", x)):
        print(f"  {k}: {byd[k] / 1e9:.3f} GB", flush=True)

    if "lm_head" in TARGET_MODULES:
        _add_lm_head_lora(model, LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout))
    else:
        print("lm_head not in TARGET_MODULES: skipping lm_head LoRA inject.", flush=True)
    if not cfg.simple_hf_loss:
        _patch_forward_cce(model)
    else:
        print("simple_hf_loss: skipping CCE patch; using HF loss (no token weights).", flush=True)

    n_cuda = torch.cuda.device_count()
    if n_cuda <= 1:
        _patch_mamba_fast_path()
    else:
        # Sharded models often retain meta/CPU-staged experts; forcing Mamba "fast path" hits
        # MmBackward device errors (gradient on meta vs cuda) during the first backward.
        print(
            "multi-GPU (n=%d): skipping _patch_mamba_fast_path — use default Mamba backward." % n_cuda,
            flush=True,
        )

    for _name, param in model.named_parameters():
        if ".lora_" in _name:
            param.data = param.data.to(torch.float32)

    examples = _load_examples(cfg.corpus_jsonl, cfg.max_seq_len)
    print(f"Examples: {len(examples)}", flush=True)
    if not examples:
        raise RuntimeError("No training examples loaded from corpus_jsonl")

    in_dev = _input_device(model)
    opt: torch.optim.AdamW | None = None
    idx = list(range(len(examples)))
    if SHUFFLE_DATASET:
        random.Random(0).shuffle(idx)

    tie = _moe_tie_helpers(model, MOE_TIE_WEIGHTS)

    bs = max(1, cfg.batch_size)
    mbs = max(1, cfg.micro_batch_size)

    max_steps_cfg = cfg.num_steps
    if not cfg.cycle_training:
        max_steps_cfg = min(cfg.num_steps, max(1, len(examples) // bs))

    step = 0
    while step < max_steps_cfg:
        if cfg.max_wall_seconds is not None and (time.time() - t_run0) >= cfg.max_wall_seconds:
            print(f"Stopping: max_wall_seconds={cfg.max_wall_seconds}", flush=True)
            break

        if cfg.cycle_training:
            batch_indices = [idx[(step * bs + j) % len(idx)] for j in range(bs)]
        else:
            batch_start = step * bs
            if batch_start >= len(idx):
                break
            batch_indices = idx[batch_start : batch_start + bs]

        batch = [examples[i] for i in batch_indices]
        if not batch:
            break
        n = len(batch)
        n_accum = max(1, math.ceil(n / mbs))
        loss_sum_acc = 0.0
        w_sum_acc = 0.0
        t_step0 = time.time()

        for mb_start in range(0, n, mbs):
            mb = batch[mb_start : mb_start + mbs]
            max_len = max(len(x["tokens"]) for x in mb)
            n_micro = len(mb)
            pi = torch.zeros(n_micro, max_len, dtype=torch.long, device=in_dev)
            pt = torch.zeros(n_micro, max_len, dtype=torch.long, device=in_dev)
            pw = torch.zeros(n_micro, max_len, dtype=torch.float32, device=in_dev)
            am = torch.zeros(n_micro, max_len, dtype=torch.long, device=in_dev)
            for i, ex in enumerate(mb):
                sl = len(ex["tokens"])
                pi[i, :sl] = torch.tensor(ex["tokens"], dtype=torch.long, device=in_dev)
                pt[i, :sl] = torch.tensor(ex["targets"], dtype=torch.long, device=in_dev)
                pw[i, :sl] = torch.tensor(ex["weights"], dtype=torch.float32, device=in_dev)
                am[i, :sl] = 1
            if cfg.simple_hf_loss:
                pt_hf = pt.clone()
                pt_hf[am == 0] = -100

            t0 = time.time()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if cfg.simple_hf_loss:
                    out = model(input_ids=pi, attention_mask=am, labels=pt_hf, use_cache=False)
                    if out.loss is None:
                        raise RuntimeError("HF loss is None")
                    loss = out.loss
                else:
                    model(input_ids=pi, attention_mask=am, labels=pt, use_cache=False)
                    pce = model._cached_per_token_ce  # type: ignore[attr-defined]
                    # pce lives on the lm_head shard (multi-GPU sequential); align pw to it.
                    pw_aligned = pw.to(pce.device) if pw.device != pce.device else pw
                    wl = pce * pw_aligned
                    ws = pw_aligned.sum()
                    lsum = wl.sum()
                    loss = lsum / ws if ws > 0 else lsum * 0.0
            (loss / n_accum).backward()
            if cfg.simple_hf_loss:
                loss_sum_acc += float(loss.detach().item())
                w_sum_acc += 1.0
            else:
                loss_sum_acc += lsum.item()
                w_sum_acc += ws.item()
            del loss
            if not cfg.simple_hf_loss:
                del pce, wl
            print(
                f"  micro: n={n_micro} max_len={max_len} wall={time.time()-t0:.2f}s "
                f"peak_GB={_peak_mem_gib_all_devices():.2f}",
                flush=True,
            )

        if opt is None:
            params = [p for p in model.parameters() if p.requires_grad]
            opt_kw = dict(
                lr=cfg.learning_rate,
                betas=(cfg.beta1, cfg.beta2),
                eps=1e-8,
                weight_decay=cfg.weight_decay,
            )
            if cfg.optimizer == "adamw_fp32":
                opt = torch.optim.AdamW(params, **opt_kw)
                print("Optimizer: torch.AdamW (fp32 states)", flush=True)
            else:
                try:
                    import bitsandbytes as bnb

                    opt = bnb.optim.AdamW8bit(params, **opt_kw)
                    print("Optimizer: bitsandbytes AdamW8bit", flush=True)
                except Exception as e:
                    print(f"bitsandbytes AdamW8bit unavailable ({e}); using torch AdamW", flush=True)
                    opt = torch.optim.AdamW(params, **opt_kw)
        # LR schedule (with optional linear warmup over cfg.warmup_steps)
        # Total horizon for decay is cfg.num_steps when explicit, else max_steps_cfg.
        sched = cfg.lr_scheduler
        if sched == "auto":
            sched = "constant" if cfg.num_steps >= 999999 else "linear"
        horizon = cfg.num_steps if cfg.num_steps < 999999 else max_steps_cfg
        horizon = max(horizon, 1)
        warm = max(0, cfg.warmup_steps)
        if step < warm:
            lr = cfg.learning_rate * (step + 1) / max(warm, 1)
        else:
            progress = (step - warm) / max(horizon - warm, 1)
            progress = min(max(progress, 0.0), 1.0)
            if sched == "constant":
                lr = cfg.learning_rate
            elif sched == "linear":
                lr = cfg.learning_rate * (1.0 - progress)
            elif sched == "cosine":
                lr = cfg.learning_rate * 0.5 * (1.0 + math.cos(math.pi * progress))
            else:
                lr = cfg.learning_rate
        for g in opt.param_groups:
            g["lr"] = lr
        tie()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1e9)
        opt.step()
        opt.zero_grad(set_to_none=True)

        lm = loss_sum_acc / w_sum_acc if w_sum_acc > 0 else 0.0
        dt = time.time() - t_step0
        peak = _peak_mem_gib_all_devices()
        print(
            f"step {step+1}/{max_steps_cfg} loss={lm:.6f} lr={lr:.2e} step_s={dt:.1f} peak_GB={peak:.2f}",
            flush=True,
        )
        if cfg.metrics_csv:
            _append_csv_row(
                cfg.metrics_csv,
                ["unix_ts", "step", "loss", "lr", "step_seconds", "peak_mem_gib_all_gpus"],
                {
                    "unix_ts": time.time(),
                    "step": step + 1,
                    "loss": lm,
                    "lr": lr,
                    "step_seconds": dt,
                    "peak_mem_gib_all_gpus": peak,
                },
            )
        step += 1

    if gpu_stop is not None:
        gpu_stop.set()

    os.makedirs(cfg.output_dir, exist_ok=True)
    model.save_pretrained(cfg.output_dir)
    from safetensors.torch import load_file, save_file

    st = os.path.join(cfg.output_dir, "adapter_model.safetensors")
    if os.path.isfile(st):
        tensors = load_file(st)
        renamed = {
            k.replace("base_model.model.lm_head.", "base_model.model.backbone.lm_head."): v
            for k, v in tensors.items()
        }
        save_file(renamed, st)
    print(f"Saved adapter to {cfg.output_dir}", flush=True)


def _smoke() -> None:
    print("SMOKE: imports only")
    import peft  # noqa: F401

    if os.environ.get("NEMOTRON_SMOKE_IMPORT_UNSLOTH"):
        import unsloth  # noqa: F401

        print("unsloth import OK")
    print("smoke OK")


def main() -> None:
    if os.environ.get("NEMOTRON_SMOKE") == "1":
        _smoke()
        return

    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--corpus-jsonl", required=True)
    ap.add_argument("--output-dir", default="./adapter_out")
    ap.add_argument("--num-steps", type=int, default=NUM_STEPS)
    ap.add_argument("--max-seq-len", type=int, default=MAX_SEQ_LEN)
    ap.add_argument(
        "--cap-gib-per-gpu",
        type=float,
        default=0.0,
        help="Uniform max_memory cap per visible GPU (GiB). Use 0 to disable. Overridden by --max-memory-gib-by-index.",
    )
    ap.add_argument(
        "--max-memory-gib-by-index",
        default="",
        help="Comma-separated GiB caps per visible GPU index, e.g. 30,30,22,22,30,22 for 3×5090+3×4090 in PCI order.",
    )
    ap.add_argument(
        "--cpu-offload-in-max-memory",
        action="store_true",
        help="Set max_memory['cpu'] to 512GiB (heavier CPU offload). Use for single-GPU 4090 smoke loads.",
    )
    ap.add_argument(
        "--device-map",
        default="balanced",
        choices=("balanced", "balanced_low_0", "auto", "sequential"),
        help="sequential: fill cuda:0..N in order (best for mixed VRAM). balanced can skip "
        "GPUs whose max_memory is smaller than the next unsplit module.",
    )
    ap.add_argument(
        "--attn",
        dest="attn_implementation",
        default="sdpa",
        choices=("eager", "sdpa", "flash_attention_2"),
        help="sdpa: PyTorch scaled-dot-product attention (default, higher throughput than eager).",
    )
    ap.add_argument("--batch-size", type=int, default=_DEFAULT_BATCH_SIZE, help="Sequences per optimizer step")
    ap.add_argument(
        "--micro-batch-size",
        type=int,
        default=_DEFAULT_MICRO_BATCH_SIZE,
        help="Micro-batch for gradient accumulation within one step",
    )
    ap.add_argument(
        "--no-tf32",
        action="store_true",
        help="Disable cuBLAS/cuDNN TF32 (slightly more deterministic, slower on Ampere+).",
    )
    ap.add_argument("--metrics-csv", default="", help="Append per-step loss / timing / peak VRAM (all GPUs)")
    ap.add_argument("--gpu-metrics-csv", default="", help="Background nvidia-smi CSV samples")
    ap.add_argument("--gpu-sample-interval", type=float, default=5.0)
    ap.add_argument(
        "--max-wall-seconds",
        type=float,
        default=0.0,
        help="Stop after this many seconds (0 = no limit). Use 3600 for a one-hour cap.",
    )
    ap.add_argument(
        "--cycle-training",
        action="store_true",
        help="Cycle examples so num_steps can exceed one epoch (good for overfit sanity / long runs).",
    )
    ap.add_argument(
        "--simple-hf-loss",
        action="store_true",
        help="Skip Cut Cross-Entropy patch; use HF labels loss (no custom token weights). Unblocks CPU/offload + Triton issues.",
    )
    ap.add_argument(
        "--unsloth-compile",
        action="store_true",
        help="Enable unsloth_force_compile (can break cut_cross_entropy with multi-GPU device_map).",
    )
    ap.add_argument(
        "--gradient-checkpointing",
        choices=("unsloth", "hf", "none"),
        default="unsloth",
        help="unsloth|hf|none. none disables checkpointing (often needed for 6×GPU MoE + device_map + Mamba backward).",
    )
    ap.add_argument("--lora-r", type=int, default=_DEFAULT_LORA_RANK)
    ap.add_argument("--lora-alpha", type=int, default=_DEFAULT_LORA_ALPHA)
    ap.add_argument("--lora-dropout", type=float, default=_DEFAULT_LORA_DROPOUT)
    ap.add_argument("--learning-rate", type=float, default=_DEFAULT_LR)
    ap.add_argument(
        "--lr-scheduler",
        choices=("constant", "linear", "cosine", "auto"),
        default="auto",
        help="auto: constant if num_steps>=999999 else linear (legacy). Otherwise pick explicitly.",
    )
    ap.add_argument("--warmup-steps", type=int, default=0)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--beta1", type=float, default=0.9)
    ap.add_argument("--beta2", type=float, default=0.95)
    ap.add_argument(
        "--optimizer",
        choices=("adamw8bit", "adamw_fp32"),
        default="adamw8bit",
        help="adamw8bit (bitsandbytes) or adamw_fp32 (torch.AdamW).",
    )
    args = ap.parse_args()

    mem_list = _parse_max_memory_gib_list(args.max_memory_gib_by_index or None)
    cap = None if args.cap_gib_per_gpu <= 0 else args.cap_gib_per_gpu
    if mem_list is not None and cap is not None:
        print("Note: using --max-memory-gib-by-index; ignoring --cap-gib-per-gpu.", flush=True)
        cap = None

    train(
        RuntimeCfg(
            model_path=args.model_path,
            corpus_jsonl=args.corpus_jsonl,
            output_dir=args.output_dir,
            num_steps=args.num_steps,
            max_seq_len=args.max_seq_len,
            cap_gib_per_gpu=cap,
            max_memory_gib_list=mem_list,
            cpu_offload_in_max_memory=args.cpu_offload_in_max_memory,
            device_map=args.device_map,
            metrics_csv=args.metrics_csv or None,
            gpu_metrics_csv=args.gpu_metrics_csv or None,
            gpu_sample_interval_s=args.gpu_sample_interval,
            max_wall_seconds=args.max_wall_seconds if args.max_wall_seconds > 0 else None,
            cycle_training=args.cycle_training,
            unsloth_force_compile=args.unsloth_compile,
            simple_hf_loss=args.simple_hf_loss,
            gradient_checkpointing=args.gradient_checkpointing,
            attn_implementation=args.attn_implementation,
            batch_size=args.batch_size,
            micro_batch_size=args.micro_batch_size,
            allow_tf32=not args.no_tf32,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            learning_rate=args.learning_rate,
            lr_scheduler=args.lr_scheduler,
            warmup_steps=args.warmup_steps,
            weight_decay=args.weight_decay,
            beta1=args.beta1,
            beta2=args.beta2,
            optimizer=args.optimizer,
        )
    )


if __name__ == "__main__":
    main()
