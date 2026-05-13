#!/usr/bin/env python3
"""
Main entry: Nemotron 30B BF16 + LoRA offline inference on **three RTX 5090** GPUs.

Hardware (this lab — confirm with ``nvidia-smi -L`` on your host):
  - Use **physical GPU indices 0, 1, 4** as the RTX 5090 pool (``CUDA_VISIBLE_DEVICES``).
  - **32 GB VRAM per GPU** (Blackwell sm_120); homogeneous **PP=3**, **TP=1** in one process.

Outputs (under ``runs/inference-3x5090-first50/`` by default):

  - ``predictions.jsonl`` / ``predictions.csv`` — per-row ``raw_output``, ``prediction``, ``correct``,
    plus ``prefill_tokens_per_sec_ttft`` (see ``nemotron_inference_home``) and generation token counts.
  - ``summary.json`` — accuracy plus aggregate prefill / batch wall-time prompt throughput stats.
  - ``vllm_flags.json`` — **exact** forwarded CLI, resolved paths, ``LLM(...)`` kwargs, and
    ``SamplingParams`` used for inference (this is the **vLLM** flag snapshot; “BLML” in notes
    usually means **vLLM**).

Evaluation matches ``nemotron-inference.ipynb`` / ``nemotron_inference_home.verify``.

Override GPU indices if your PCI layout differs::

  export NEMOTRON_5090_CVD=0,1,4

Extra CLI flags are forwarded to ``nemotron_inference_home.py`` (optional ``--``)::

  uv run python nemotron_inference_3x5090_main.py --limit 50 -- --enforce-eager
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def _repo_root() -> Path:
    return Path(__file__).resolve().parent


def _with_defaults_for_5090_pool(rest: list[str]) -> list[str]:
    """Optional stability flags for Nemotron-H + PP on 32 GB cards (only if absent)."""

    def has(flag: str) -> bool:
        return any(a == flag or a.startswith(f"{flag}=") for a in rest)

    out = list(rest)
    if not has("--no-prefix-cache"):
        out.append("--no-prefix-cache")
    return out


def main() -> None:
    repo = _repo_root()
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", os.environ.get("NEMOTRON_5090_CVD", "0,1,4"))
    os.environ.setdefault("NEMOTRON_TP", "1")
    os.environ.setdefault("NEMOTRON_PP", "3")
    os.environ.setdefault("NEMOTRON_SHARDS", "1")
    os.environ.setdefault("NEMOTRON_MAX_NUM_SEQS", "64")
    os.environ.setdefault("NEMOTRON_GPU_MEM_UTIL", "0.85")
    os.environ.setdefault("VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS", "0")

    p = argparse.ArgumentParser(
        description="Launch Nemotron inference pinned to three RTX 5090 GPUs (TP=1, PP=3).",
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
        help="Override output directory (default: runs/inference-3x5090-first50).",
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
            str(repo / "runs" / "inference-3x5090-first50"),
        )
    )

    rest_clean = _with_defaults_for_5090_pool([a for a in rest if a != "--"])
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
