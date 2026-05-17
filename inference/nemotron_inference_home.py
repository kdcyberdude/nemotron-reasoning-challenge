#!/usr/bin/env python3
"""
Offline Nemotron-3-Nano-30B-A3B-BF16 + LoRA inference (vLLM), aligned with Kaggle
`nemotron-inference.ipynb` for **BF16, no quantisation** (best-quality path).

Environment (recommended): **uv** project at repo root (`pyproject.toml` + `uv.lock`).

  cd /path/to/nemotron
  uv sync
  source .venv/bin/activate
  # or: uv run python nemotron_inference_home.py ...

Parallelism (32 attention heads — **tensor_parallel_size** must divide 32, so **not 3**):

  - **Homogeneous six GPUs** (same SM): `tensor_parallel_size=1`,
    `pipeline_parallel_size=6` — one PP rank per GPU (~⅙ of layers each).

  - **Mixed RTX 4090 (24 GiB) + RTX 5090 (32 GiB)** (this lab): one vLLM process
    across *both* SM families hits shared Triton JIT (`griddepcontrol` / sm_90 vs
    sm_89). Official [Parallelism and Scaling](https://docs.vllm.ai/en/latest/serving/parallelism_scaling/)
    covers TP/PP layout but not a supported “mixed SM” mode; see `MIXED_ARCH_MESSAGE`
    in this file for GitHub R&D links. Use **two BF16 processes** that each see **only
    one architecture**, together covering **all six GPUs** (split rows by id):

    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    export NEMOTRON_PP=3
    CUDA_VISIBLE_DEVICES=0,1,4 uv run python nemotron_inference_home.py ... --shard-id 0 --shards 2 &
    CUDA_VISIBLE_DEVICES=2,3,5 uv run python nemotron_inference_home.py ... --shard-id 1 --shards 2 &
    wait

  Merge `runs/.../shard*/predictions.jsonl` for downstream scoring.

After a crash, kill stray `VLLM::Worker_*` PIDs (`nvidia-smi`) before retrying.
Corrupt LoRA: `SafetensorError: incomplete metadata` → re-copy `adapter_model.safetensors`.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import multiprocessing
import os
import statistics
import re
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

# Optional: keep HF from pulling TF/JAX in some environments
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TRANSFORMERS_NO_FLAX", "1")

REQUIRED_ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")

MIXED_ARCH_MESSAGE = """\
Visible CUDA devices use more than one compute capability (e.g. RTX 4090 sm_89
and RTX 5090 sm_120). A single vLLM worker pool then hits Triton/ptxas errors
when Ada workers load Blackwell-only PTX.

vLLM docs ([Parallelism and Scaling](https://docs.vllm.ai/en/latest/serving/parallelism_scaling/))
describe tensor vs pipeline parallel and PCIe/NVLink trade-offs, but they do
**not** promise safe single-process inference across **different GPU generations**
with shared JIT. Experimental work on uneven / heterogeneous TP lives on GitHub
(e.g. [heterogeneous TP per PP stage](https://github.com/vllm-project/vllm/issues/27239),
[PR #18079](https://github.com/vllm-project/vllm/pull/18079)) — not a stable toggle
you can flip today for Ada+Blackwell in one `LLM()`.

**Practical BF16 path:** two processes, each homogeneous (`--shard-id` /
`--shards`, or `scripts/run_home_inference_mixed_dual.sh`):

  export CUDA_DEVICE_ORDER=PCI_BUS_ID
  export NEMOTRON_PP=3
  CUDA_VISIBLE_DEVICES=0,1,4 uv run python nemotron_inference_home.py \\
    --model ... --adapter ... --data-dir ... --working-dir runs/infer \\
    --shard-id 0 --shards 2 &
  CUDA_VISIBLE_DEVICES=2,3,5 uv run python nemotron_inference_home.py \\
    --model ... --adapter ... --data-dir ... --working-dir runs/infer \\
    --shard-id 1 --shards 2 &
  wait

Outputs land under runs/infer/shard0/ and runs/infer/shard1/ (merge jsonl for eval).
Each run also writes ``vllm_flags.json`` (exact CLI + ``LLM`` / ``SamplingParams`` kwargs) and
per-row prefill estimates when vLLM exposes ``RequestOutput.metrics``.
"""

BOXED_SUFFIX = (
    "\nPlease put your final answer inside `\\boxed{}`. "
    "For example: `\\boxed{your answer}`"
)


def cache_model(
    path: str | Path,
    exts: tuple[str, ...] = (".bin", ".pt", ".safetensors"),
    num_workers: int | None = None,
    chunk_mb: int = 256,
) -> int:
    def warmup_file(fpath: Path) -> tuple[Path, int]:
        chunk_size = chunk_mb * 1024 * 1024
        total = 0
        with open(fpath, "rb") as f:
            while True:
                data = f.read(chunk_size)
                if not data:
                    break
                total += len(data)
        return fpath, total

    path = Path(path)
    files = (
        [p for p in path.rglob("*") if p.is_file() and str(p).endswith(exts)]
        if path.is_dir()
        else [path] if path.exists() else []
    )
    if not files:
        print(f"No model files found to cache at: {path}")
        return 0

    if num_workers is None:
        num_workers = min(multiprocessing.cpu_count(), 8)

    print(f"[cache_model] {len(files)} file(s), {num_workers} worker(s)")
    t0 = time.time()
    total_bytes = 0
    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        futures = {pool.submit(warmup_file, f): f for f in files}
        for i, fut in enumerate(as_completed(futures), 1):
            fpath, n = fut.result()
            total_bytes += n
            print(f"[{i}/{len(files)}] cached {fpath.name}")

    elapsed = time.time() - t0
    gb = total_bytes / 1024**3
    print(f"[cache_model] total read ≈ {gb:.2f} GB in {elapsed:.2f} s")
    return total_bytes


def extract_final_answer(text: str | None) -> str:
    if text is None:
        return "NOT_FOUND"

    # Find the LAST \boxed{ and take everything on that same line up to the
    # LAST '}' on that line. This correctly handles answers that start with '}'
    # (equation_numeric_deduce uses '}' as a unary-minus prefix), AND avoids
    # grabbing post-closing content like the '$' in '\boxed{22}$'.
    needle = r"\boxed{"
    idx = text.rfind(needle)
    if idx != -1:
        line = text[idx + len(needle):].split('\n', 1)[0]
        close = line.rfind('}')
        return line[:close].strip() if close != -1 else line.strip()

    patterns = [
        r"The final answer is:\s*([^\n]+)",
        r"Final answer is:\s*([^\n]+)",
        r"Final answer\s*[:：]\s*([^\n]+)",
        r"final answer\s*[:：]\s*([^\n]+)",
    ]
    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            return matches[-1].strip()

    matches = re.findall(r"-?\d+(?:\.\d+)?", text)
    if matches:
        return matches[-1]

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else "NOT_FOUND"


def verify(stored_answer: str, predicted: str) -> bool:
    stored_answer = stored_answer.strip()
    predicted = predicted.strip()
    try:
        return math.isclose(
            float(stored_answer),
            float(predicted),
            rel_tol=1e-2,
            abs_tol=1e-5,
        )
    except Exception:
        return predicted.lower() == stored_answer.lower()


def load_completed_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    done: set[str] = set()
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            done.add(str(row["id"]))
    return done


def append_jsonl(path: Path, record: dict) -> None:
    with path.open("a") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def ttft_prefill_tokens_per_sec(output: object) -> tuple[float | None, dict]:
    """
    Approximate prefill throughput using vLLM's RequestMetrics schedule→first-token
    interval (same window commonly used as TTFT). Requires ``disable_log_stats=False``.
    """
    detail: dict = {}
    m = getattr(output, "metrics", None)
    pts = getattr(output, "prompt_token_ids", None)
    n = len(pts) if pts else 0
    detail["prompt_token_count"] = n
    if not m or n <= 0:
        detail["reason"] = "missing_metrics_or_prompt_token_ids"
        return None, detail
    t0 = getattr(m, "first_scheduled_time", None)
    t1 = getattr(m, "first_token_time", None)
    detail["first_scheduled_time"] = t0
    detail["first_token_time"] = t1
    if t0 is None or t1 is None:
        detail["reason"] = "missing_first_scheduled_time_or_first_token_time"
        return None, detail
    dt = float(t1) - float(t0)
    detail["ttft_seconds"] = dt
    if dt <= 0:
        detail["reason"] = "non_positive_ttft_window"
        return None, detail
    detail["method"] = "prompt_token_count / (first_token_time - first_scheduled_time)"
    return n / dt, detail


def jsonable_llm_kwargs(kw: dict) -> dict:
    out: dict = {}
    for k, v in kw.items():
        if isinstance(v, Path):
            out[k] = str(v)
        elif isinstance(v, (str, int, float, bool)) or v is None:
            out[k] = v
        elif isinstance(v, (list, tuple)) and all(isinstance(x, (int, float, str, bool, type(None))) for x in v):
            out[k] = list(v)
        else:
            out[k] = repr(v)
    return out


def write_vllm_flags(
    path: Path,
    *,
    invocation_argv: list[str],
    args_ns: argparse.Namespace,
    llm_kwargs: dict,
    sampling_params: dict,
    cuda_visible_devices: str | None,
) -> None:
    def arg_paths() -> dict[str, str | int | float | bool | None]:
        return {
            "model": str(args_ns.model),
            "adapter": str(args_ns.adapter) if args_ns.adapter is not None else None,
            "data_dir": str(args_ns.data_dir),
            "working_dir": str(args_ns.working_dir),
            "tensor_parallel_size": args_ns.tensor_parallel_size,
            "pipeline_parallel_size": args_ns.pipeline_parallel_size,
            "batch_size": args_ns.batch_size,
            "max_num_seqs": args_ns.max_num_seqs,
            "gpu_memory_utilization": args_ns.gpu_memory_utilization,
            "max_model_len": args_ns.max_model_len,
            "max_tokens": args_ns.max_tokens,
            "limit": args_ns.limit,
            "no_prefix_cache": args_ns.no_prefix_cache,
            "enforce_eager": args_ns.enforce_eager,
            "skip_cache_warmup": args_ns.skip_cache_warmup,
            "no_lora": args_ns.no_lora,
            "dry_run": args_ns.dry_run,
            "shards": args_ns.shards,
            "shard_id": args_ns.shard_id,
        }

    try:
        import vllm

        vver = getattr(vllm, "__version__", "unknown")
    except Exception:
        vver = "unknown"

    doc = {
        "vllm_version": vver,
        "cuda_visible_devices": cuda_visible_devices,
        "invocation_argv": invocation_argv,
        "resolved_args": arg_paths(),
        "llm_init_kwargs": jsonable_llm_kwargs(llm_kwargs),
        "sampling_params": sampling_params,
        "prefill_throughput_note": (
            "Per-row ``prefill_tokens_per_sec_ttft`` uses "
            "len(prompt_token_ids) / (first_token_time - first_scheduled_time) from "
            "vLLM RequestOutput.metrics (requires disable_log_stats=False on LLM)."
        ),
    }
    path.write_text(json.dumps(doc, indent=2))


def read_attention_heads(model_path: Path) -> int | None:
    cfg_path = model_path / "config.json"
    if not cfg_path.is_file():
        return None
    cfg = json.loads(cfg_path.read_text())
    for key in ("num_attention_heads", "n_head", "n_heads"):
        v = cfg.get(key)
        if isinstance(v, int) and v > 0:
            return v
    return None


def validate_parallelism(
    *, model_path: Path, tensor_parallel_size: int, pipeline_parallel_size: int
) -> None:
    heads = read_attention_heads(model_path)
    if heads is None:
        print(
            "Warning: could not read num_attention_heads from config.json; "
            "skip TP/head divisibility check.",
            file=sys.stderr,
        )
        return
    if heads % tensor_parallel_size != 0:
        raise SystemExit(
            f"tensor_parallel_size={tensor_parallel_size} must divide "
            f"num_attention_heads={heads} (from {model_path / 'config.json'})."
        )
    print(f"Parallelism check OK: num_attention_heads={heads}, TP={tensor_parallel_size}, PP={pipeline_parallel_size}")


def log_visible_gpus() -> None:
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available. Activate a GPU env and drivers.")
    n = torch.cuda.device_count()
    names = [torch.cuda.get_device_name(i) for i in range(n)]
    caps = [torch.cuda.get_device_capability(i) for i in range(n)]
    print(f"Visible CUDA devices: {n}")
    for i, (name, cap) in enumerate(zip(names, caps)):
        print(f"  [{i}] {name}  sm_{cap[0]}{cap[1]}")
    archs = {tuple(torch.cuda.get_device_capability(i)) for i in range(n)}
    if len(archs) > 1:
        print(
            "Note: mixed GPU compute capabilities (e.g. 4090 + 5090). "
            "tensor_parallel_size>1 can hit cross-arch Triton issues; "
            "pipeline_parallel with TP=1 (default for six GPUs) uses one rank per GPU.",
            file=sys.stderr,
        )


def validate_world_size(tensor_parallel_size: int, pipeline_parallel_size: int) -> None:
    import torch

    n = torch.cuda.device_count()
    world = tensor_parallel_size * pipeline_parallel_size
    if n != world:
        raise SystemExit(
            f"Visible GPU count is {n} but tensor_parallel_size × pipeline_parallel_size "
            f"= {tensor_parallel_size} × {pipeline_parallel_size} = {world}. "
            f"Set CUDA_VISIBLE_DEVICES to exactly {world} physical GPUs (see nvidia-smi -L)."
        )
    print(f"World size check OK: {n} visible GPU(s) == TP×PP = {world}.")


def visible_gpu_count_from_env() -> int | None:
    """If CUDA_VISIBLE_DEVICES lists indices, return how many; else None (interpret as all)."""
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip() != ""]
    return len(parts) if parts else None


def mixed_cuda_architectures() -> bool:
    import torch

    if not torch.cuda.is_available():
        return False
    n = torch.cuda.device_count()
    if n < 2:
        return False
    caps = {torch.cuda.get_device_capability(i) for i in range(n)}
    return len(caps) > 1


def find_default_adapter(project_root: Path) -> Path | None:
    for config_path in project_root.rglob("adapter_config.json"):
        adapter_dir = config_path.parent
        if all((adapter_dir / name).exists() for name in REQUIRED_ADAPTER_FILES):
            return adapter_dir
    return None


def build_prompts(df, tokenizer):
    prompts = []
    for prompt in df["prompt"].tolist():
        user_content = prompt + BOXED_SUFFIX
        try:
            prompt_text = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_content}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
        except TypeError:
            prompt_text = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_content}],
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            prompt_text = user_content
        prompts.append(prompt_text)
    return prompts


def write_summary(
    *,
    path: Path,
    adapter_label: str,
    model_path: Path,
    total_rows: int,
    correct_total: int,
    elapsed_seconds: float,
    batch_size: int,
    tensor_parallel_size: int,
    pipeline_parallel_size: int,
    max_num_seqs: int,
    gpu_memory_utilization: float,
    max_model_len: int,
    max_tokens: int,
    used_lora: bool,
    shard_id: int | None,
    shards: int,
    extras: dict | None = None,
) -> None:
    summary = {
        "adapter": adapter_label,
        "model": str(model_path),
        "rows_total": total_rows,
        "correct_total": correct_total,
        "accuracy_total": correct_total / total_rows if total_rows else 0.0,
        "elapsed_seconds": elapsed_seconds,
        "max_lora_rank": 32 if used_lora else None,
        "used_lora": used_lora,
        "shard_id": shard_id,
        "shards": shards,
        "max_tokens": max_tokens,
        "top_p": 1.0,
        "temperature": 0.0,
        "max_num_seqs": max_num_seqs,
        "gpu_memory_utilization": gpu_memory_utilization,
        "max_model_len": max_model_len,
        "batch_size": batch_size,
        "tensor_parallel_size": tensor_parallel_size,
        "pipeline_parallel_size": pipeline_parallel_size,
    }
    if extras:
        summary.update(extras)
    path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def parse_args() -> argparse.Namespace:
    repo = Path(__file__).resolve().parent
    default_model = os.environ.get("NEMOTRON_MODEL_PATH") or (
        "/home/kd/Desktop/proj/kaggle/nemotron/models/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"
    )
    default_data = os.environ.get("NEMOTRON_DATA_DIR") or str(repo / "dataset")
    default_work = os.environ.get("NEMOTRON_WORKING_DIR") or str(repo / "runs" / "home-inference")

    p = argparse.ArgumentParser(description="Nemotron 30B BF16 + LoRA offline inference (vLLM, multi-GPU).")
    p.add_argument("--model", type=Path, default=Path(default_model), help="HF model directory (local snapshot).")
    p.add_argument(
        "--adapter",
        type=Path,
        default=None,
        help="LoRA adapter directory (adapter_config.json + adapter_model.safetensors).",
    )
    p.add_argument("--data-dir", type=Path, default=Path(default_data), help="Directory containing train.csv.")
    p.add_argument("--working-dir", type=Path, default=Path(default_work), help="Output jsonl/csv/summary.")
    p.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=int(os.environ.get("NEMOTRON_TP", "1")),
        help="Tensor parallel size (must divide num_attention_heads, often 32).",
    )
    p.add_argument(
        "--pipeline-parallel-size",
        type=int,
        default=int(os.environ.get("NEMOTRON_PP", "6")),
        help="Pipeline parallel size (six-GPU default: 6 with TP=1).",
    )
    p.add_argument("--batch-size", type=int, default=32, help="Rows per generate() call (notebook uses 32).")
    p.add_argument(
        "--max-num-seqs",
        type=int,
        default=int(os.environ.get("NEMOTRON_MAX_NUM_SEQS", "64")),
        help="vLLM max concurrent sequences (notebook default 64).",
    )
    p.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=float(os.environ.get("NEMOTRON_GPU_MEM_UTIL", "0.85")),
        help="vLLM fraction of per-GPU memory (notebook 0.85).",
    )
    p.add_argument("--max-model-len", type=int, default=8192, help="Context length cap.")
    p.add_argument("--max-tokens", type=int, default=7680, help="Max new tokens per row.")
    p.add_argument("--limit", type=int, default=None, help="Process at most N rows (smoke test).")
    p.add_argument(
        "--no-prefix-cache",
        action="store_true",
        help="Disable prefix caching (saves VRAM on Mamba/NemotronH; recommended for PP on 32 GB cards).",
    )
    p.add_argument(
        "--enforce-eager",
        action="store_true",
        help="Disable CUDA graphs in vLLM (lower peak VRAM during init; slightly slower decode).",
    )
    p.add_argument("--skip-cache-warmup", action="store_true", help="Skip sequential disk read of weights.")
    p.add_argument(
        "--no-lora",
        action="store_true",
        help="Run base model only (no LoRA). Use to sanity-check parallelism when adapter files are missing or corrupt.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate paths and parallelism only (no CUDA / no vLLM import).",
    )
    p.add_argument(
        "--shards",
        type=int,
        default=int(os.environ.get("NEMOTRON_SHARDS", "1")),
        help="Split train rows across N deterministic shards (by id). Use 2 on mixed 4090+5090 boxes.",
    )
    p.add_argument(
        "--shard-id",
        type=int,
        default=None,
        help="0-based shard index; required when --shards > 1.",
    )
    return p.parse_args()


def main() -> None:
    invocation_argv = list(sys.argv)
    args = parse_args()
    model_path: Path = args.model.expanduser().resolve()
    data_dir: Path = args.data_dir.expanduser().resolve()
    working: Path = args.working_dir.expanduser().resolve()

    if not model_path.is_dir():
        raise SystemExit(f"Model path is not a directory: {model_path}")
    train_csv = data_dir / "train.csv"
    if not train_csv.is_file():
        raise SystemExit(f"Missing train.csv under data dir: {train_csv}")

    if args.shards < 1:
        raise SystemExit("--shards must be >= 1")
    if args.shards > 1:
        if args.shard_id is None:
            raise SystemExit("--shard-id is required when --shards > 1")
        if not (0 <= args.shard_id < args.shards):
            raise SystemExit("--shard-id must satisfy 0 <= shard-id < --shards")
        working = working / f"shard{args.shard_id}"
    repo_root = Path(__file__).resolve().parent
    env_adapter = os.environ.get("NEMOTRON_ADAPTER_PATH")
    adapter_dir = args.adapter
    if adapter_dir is None and env_adapter:
        adapter_dir = Path(env_adapter)
    if adapter_dir is None and not args.no_lora:
        found = find_default_adapter(repo_root)
        if found is None:
            raise SystemExit(
                "Pass --adapter, set NEMOTRON_ADAPTER_PATH, or place adapter under the repo tree."
            )
        adapter_dir = found
    elif adapter_dir is None:
        adapter_dir = repo_root  # placeholder; not used when --no-lora
    else:
        adapter_dir = adapter_dir.expanduser().resolve()

    if not args.no_lora:
        if not all((adapter_dir / name).exists() for name in REQUIRED_ADAPTER_FILES):
            raise SystemExit(f"Adapter dir missing files: {adapter_dir}")
    else:
        print("Running with --no-lora (base model only).")

    validate_parallelism(
        model_path=model_path,
        tensor_parallel_size=args.tensor_parallel_size,
        pipeline_parallel_size=args.pipeline_parallel_size,
    )

    working.mkdir(parents=True, exist_ok=True)
    results_path = working / "predictions.jsonl"
    summary_path = working / "summary.json"
    csv_path = working / "predictions.csv"

    world = args.tensor_parallel_size * args.pipeline_parallel_size
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "(all)")
    print(f"CUDA_VISIBLE_DEVICES={visible}  world_size(TP*PP)={world}")

    if args.dry_run:
        world = args.tensor_parallel_size * args.pipeline_parallel_size
        env_n = visible_gpu_count_from_env()
        if env_n is not None and env_n != world:
            raise SystemExit(
                f"CUDA_VISIBLE_DEVICES lists {env_n} GPU(s) but TP×PP={world}. "
                f"Adjust env or pass --tensor-parallel-size / --pipeline-parallel-size."
            )
        if env_n is not None:
            print(f"Dry run: CUDA_VISIBLE_DEVICES count {env_n} matches TP×PP={world}.")
        print("Dry run: paths and head/TP check OK; exiting before CUDA / vLLM.")
        return

    log_visible_gpus()
    validate_world_size(args.tensor_parallel_size, args.pipeline_parallel_size)
    if mixed_cuda_architectures():
        raise SystemExit(MIXED_ARCH_MESSAGE)

    if not args.skip_cache_warmup:
        cache_model(model_path, num_workers=min(16, multiprocessing.cpu_count()), chunk_mb=1024)

    train_df = pd.read_csv(train_csv)
    if args.shards > 1:
        mask = train_df["id"].astype(str).map(
            lambda s: zlib.crc32(s.encode("utf-8")) % args.shards == args.shard_id
        )
        train_df = train_df[mask].reset_index(drop=True)
        print(f"Shard {args.shard_id}/{args.shards}: {len(train_df)} row(s) in this shard (by id).")
    if args.limit is not None:
        train_df = train_df.head(args.limit).reset_index(drop=True)

    completed = load_completed_ids(results_path)
    if completed:
        train_df = train_df[~train_df["id"].astype(str).isin(completed)].reset_index(drop=True)
        print(f"Resuming with {len(completed)} completed rows; {len(train_df)} remaining")
    else:
        print(f"Running {len(train_df)} train rows")

    if train_df.empty:
        print("Nothing left to run.")
        return

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    llm_kwargs: dict = dict(
        model=str(model_path),
        tensor_parallel_size=args.tensor_parallel_size,
        pipeline_parallel_size=args.pipeline_parallel_size,
        max_num_seqs=args.max_num_seqs,
        gpu_memory_utilization=args.gpu_memory_utilization,
        dtype="auto",
        max_model_len=args.max_model_len,
        trust_remote_code=True,
        enable_lora=not args.no_lora,
        enable_prefix_caching=not args.no_prefix_cache,
        enable_chunked_prefill=True,
        enforce_eager=args.enforce_eager,
    )
    if not args.no_lora:
        llm_kwargs["max_lora_rank"] = 32

    import inspect

    if "disable_log_stats" in inspect.signature(LLM.__init__).parameters:
        llm_kwargs["disable_log_stats"] = False

    sampling_params = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=args.max_tokens)
    sampling_params_dict = {
        "temperature": float(sampling_params.temperature),
        "top_p": float(sampling_params.top_p),
        "max_tokens": int(sampling_params.max_tokens),
    }

    args_for_flags = copy.copy(args)
    args_for_flags.adapter = adapter_dir if not args.no_lora else None
    args_for_flags.working_dir = working
    vllm_flags_path = working / "vllm_flags.json"
    write_vllm_flags(
        vllm_flags_path,
        invocation_argv=invocation_argv,
        args_ns=args_for_flags,
        llm_kwargs=llm_kwargs,
        sampling_params=sampling_params_dict,
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
    )

    llm = LLM(**llm_kwargs)
    tokenizer = llm.get_tokenizer()
    lora_req = None if args.no_lora else LoRARequest("adapter", 1, str(adapter_dir))

    run_started = time.time()
    processed_this_run = 0
    batch_size = args.batch_size
    batch_wall_prompt_tokens_per_sec: list[float] = []

    for start in range(0, len(train_df), batch_size):
        batch_df = train_df.iloc[start : start + batch_size].reset_index(drop=True)
        prompts = build_prompts(batch_df, tokenizer)
        batch_started = time.time()
        gen_kw = dict(sampling_params=sampling_params)
        if lora_req is not None:
            gen_kw["lora_request"] = lora_req
        outputs = llm.generate(prompts, **gen_kw)
        batch_elapsed = time.time() - batch_started

        batch_prompt_tokens = 0
        for output in outputs:
            pts = getattr(output, "prompt_token_ids", None)
            batch_prompt_tokens += len(pts) if pts else 0
        if batch_elapsed > 0 and batch_prompt_tokens > 0:
            batch_wall_prompt_tokens_per_sec.append(batch_prompt_tokens / batch_elapsed)

        for row, output in zip(batch_df.itertuples(index=False), outputs):
            raw_text = output.outputs[0].text
            pred = extract_final_answer(raw_text)
            ok = verify(str(row.answer), pred)
            ptps, ptd = ttft_prefill_tokens_per_sec(output)
            n_gen = len(output.outputs[0].token_ids) if output.outputs else 0
            append_jsonl(
                results_path,
                {
                    "id": str(row.id),
                    "answer": str(row.answer),
                    "prediction": pred,
                    "correct": ok,
                    "raw_output": raw_text,
                    "generation_token_count": n_gen,
                    "prefill_tokens_per_sec_ttft": ptps,
                    "prefill_ttft_detail": ptd,
                },
            )

        processed_this_run += len(batch_df)
        done_total = len(completed) + processed_this_run
        bw = batch_prompt_tokens / batch_elapsed if batch_elapsed > 0 else 0.0
        print(
            f"Batch {start // batch_size + 1}: rows {done_total}/{len(completed) + len(train_df)} "
            f"batch_seconds={batch_elapsed:.1f} "
            f"batch_prompt_tokens={batch_prompt_tokens} "
            f"batch_wall_prompt_tokens_per_sec={bw:.1f}"
        )

    all_records: list[dict] = []
    with results_path.open() as handle:
        for line in handle:
            line = line.strip()
            if line:
                all_records.append(json.loads(line))

    pd.DataFrame(all_records).to_csv(csv_path, index=False)
    correct_total = sum(int(row.get("correct", False)) for row in all_records)

    ttft_rates = [
        float(r["prefill_tokens_per_sec_ttft"])
        for r in all_records
        if isinstance(r.get("prefill_tokens_per_sec_ttft"), (int, float))
    ]
    weighted_prompt = 0.0
    weighted_ttft = 0.0
    for r in all_records:
        d = r.get("prefill_ttft_detail")
        if not isinstance(d, dict):
            continue
        n = d.get("prompt_token_count")
        dt = d.get("ttft_seconds")
        if isinstance(n, int) and n > 0 and isinstance(dt, (int, float)) and dt > 0:
            weighted_prompt += float(n)
            weighted_ttft += float(dt)

    summary_extras = {
        "vllm_flags_json": "vllm_flags.json",
        "mean_prefill_tokens_per_sec_ttft": statistics.mean(ttft_rates) if ttft_rates else None,
        "median_prefill_tokens_per_sec_ttft": statistics.median(ttft_rates) if ttft_rates else None,
        "aggregate_prefill_tokens_per_sec_ttft_weighted": (
            weighted_prompt / weighted_ttft if weighted_ttft > 0 else None
        ),
        "mean_batch_wall_prompt_tokens_per_sec": (
            statistics.mean(batch_wall_prompt_tokens_per_sec)
            if batch_wall_prompt_tokens_per_sec
            else None
        ),
        "batch_wall_prompt_tokens_per_sec_note": (
            "sum(prompt_token_ids) / batch wall seconds for each generate() call; "
            "includes decode time, so it is a lower bound on isolated prefill throughput."
        ),
    }

    write_summary(
        path=summary_path,
        adapter_label=str(adapter_dir) if not args.no_lora else "(no-lora)",
        model_path=model_path,
        total_rows=len(all_records),
        correct_total=correct_total,
        elapsed_seconds=time.time() - run_started,
        batch_size=batch_size,
        tensor_parallel_size=args.tensor_parallel_size,
        pipeline_parallel_size=args.pipeline_parallel_size,
        max_num_seqs=args.max_num_seqs,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        max_tokens=args.max_tokens,
        used_lora=not args.no_lora,
        shard_id=args.shard_id if args.shards > 1 else None,
        shards=args.shards,
        extras=summary_extras,
    )
    print(f"Wrote {results_path}, {csv_path}, {summary_path}, and {vllm_flags_path}")


if __name__ == "__main__":
    main()
