#!/usr/bin/env python3
"""
Main entry: Nemotron 30B BF16 + LoRA offline inference on **three RTX 4090** GPUs.

Hardware (this lab — confirm with ``nvidia-smi -L`` on your host):
  - Use **physical GPU indices 2, 3, 5** as the RTX 4090 pool (``CUDA_VISIBLE_DEVICES``).
  - **32 GB VRAM per GPU** per deployment naming; on this host ``nvidia-smi`` may
    report **~24 GiB** total per RTX 4090 — the launcher injects conservative
    ``--max-model-len`` / concurrency defaults unless you override them.
  - **Pipeline parallel = 3**, **tensor parallel = 1** so all three cards are
    homogeneous Ada (avoids mixed-5090/4090 Triton issues in one process).

Evaluation (same as ``nemotron-inference.ipynb`` / ``nemotron_inference_home.verify``):
  - ``extract_final_answer`` on model text (``\\boxed{}``, “Final answer:”, last
    number, else last non-empty line).
  - Compare to CSV ``answer``: if both parse as floats, ``math.isclose`` with
    ``rel_tol=1e-2``, ``abs_tol=1e-5``; else case-insensitive string equality.

Defaults: first **50** ``train.csv`` rows, Kaggle Kiên adapter under
``submissions/kaggle-tinker-adapter/``, outputs under ``runs/inference-3x4090-first50/``.

Override GPU indices if your PCI layout differs::

  export NEMOTRON_4090_CVD=2,3,5

The launcher also appends VRAM-safe defaults (including ``--skip-cache-warmup``)
unless you already pass the same flag. Any extra flags are forwarded to
``nemotron_inference_home.py`` (optional ``--`` separator)::

  uv run python nemotron_inference_3x4090_main.py --limit 50 -- --max-model-len 8192
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def _repo_root() -> Path:
    return Path(__file__).resolve().parent


def _with_defaults_for_4090_pool(rest: list[str]) -> list[str]:
    """Append VRAM-safe flags only if the user did not already set them."""

    def has(flag: str) -> bool:
        return any(a == flag or a.startswith(f"{flag}=") for a in rest)

    out = list(rest)
    if not has("--max-model-len"):
        out += ["--max-model-len", "4096"]
    if not has("--gpu-memory-utilization"):
        out += ["--gpu-memory-utilization", "0.72"]
    if not has("--max-num-seqs"):
        out += ["--max-num-seqs", "1"]
    if not has("--batch-size"):
        out += ["--batch-size", "1"]
    if not has("--no-prefix-cache"):
        out.append("--no-prefix-cache")
    if not has("--enforce-eager"):
        out.append("--enforce-eager")
    if not has("--skip-cache-warmup"):
        out.append("--skip-cache-warmup")
    return out


def main() -> None:
    repo = _repo_root()
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", os.environ.get("NEMOTRON_4090_CVD", "2,3,5"))
    os.environ.setdefault("NEMOTRON_TP", "1")
    os.environ.setdefault("NEMOTRON_PP", "3")
    os.environ.setdefault("NEMOTRON_SHARDS", "1")
    os.environ.setdefault("VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS", "0")

    p = argparse.ArgumentParser(
        description="Launch Nemotron inference pinned to the three RTX 4090 GPUs.",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=int(os.environ.get("NEMOTRON_LIMIT", "50")),
        help="Number of train.csv rows from the top (default 50).",
    )
    p.add_argument(
        "--working-dir",
        type=Path,
        default=None,
        help="Override output directory (default: runs/inference-3x4090-first50).",
    )
    args_launch, rest = p.parse_known_args()

    model = os.environ.get(
        "NEMOTRON_MODEL_PATH",
        str(repo / "models" / "NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"),
    )
    adapter = os.environ.get(
        "NEMOTRON_ADAPTER_PATH",
        str(repo / "submissions" / "kaggle-tinker-adapter"),
    )
    data = os.environ.get("NEMOTRON_DATA_DIR", str(repo / "dataset"))
    work = args_launch.working_dir or Path(
        os.environ.get(
            "NEMOTRON_WORKING_DIR",
            str(repo / "runs" / "inference-3x4090-first50"),
        )
    )

    rest_clean = _with_defaults_for_4090_pool([a for a in rest if a != "--"])
    argv = [
        "nemotron_inference_home.py",
        "--model",
        model,
        "--adapter",
        str(adapter),
        "--data-dir",
        data,
        "--working-dir",
        str(work),
        "--tensor-parallel-size",
        "1",
        "--pipeline-parallel-size",
        "3",
        "--limit",
        str(args_launch.limit),
        *rest_clean,
    ]
    sys.argv = argv

    from nemotron_inference_home import main as home_main

    home_main()


if __name__ == "__main__":
    main()
