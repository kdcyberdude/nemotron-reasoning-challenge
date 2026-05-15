"""Thin wrapper: convert a JSONL training corpus (synthetic or teacher-distilled)
to the CSV format `scripts/sft_4b_single_4090.py` consumes, then run SFT.

Designed for single-GPU runs (4090 24 GB) so axes can train in parallel on
separate GPUs.

JSONL formats accepted:
- Synthetic puzzle:    {"id", "prompt", "answer", ...other fields ignored}
- Teacher distillation: {"id", "prompt", "trace", "gold", ...}
  When --use-trace is set, target = trace (the full CoT), else target = gold/answer.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SFT_SCRIPT = ROOT / "scripts" / "sft_4b_single_4090.py"


def jsonl_to_csv(jsonl_path: str, csv_path: str, use_trace: bool) -> int:
    n = 0
    with open(jsonl_path) as fin, open(csv_path, "w", newline="") as fout:
        w = csv.DictWriter(fout, fieldnames=["id", "prompt", "answer"])
        w.writeheader()
        for line in fin:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            target = None
            if use_trace and "trace" in row:
                target = row["trace"]
            elif "answer" in row:
                target = row["answer"]
            elif "gold" in row:
                target = row["gold"]
            if target is None:
                continue
            w.writerow({
                "id": row.get("id", f"row_{n}"),
                "prompt": row["prompt"],
                "answer": target,
            })
            n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-jsonl", required=True, help="JSONL training corpus")
    ap.add_argument("--output-dir", required=True, help="Where the LoRA adapter + logs land")
    ap.add_argument("--use-trace", action="store_true",
                    help="Use the 'trace' field (full CoT) instead of 'answer'. Required for teacher-distilled data.")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--max-seq", type=int, default=4096,
                    help="Lower than full 12k for eqnum since puzzles are short")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-steps", type=int, default=0,
                    help="0 = full epochs; non-zero caps optimizer steps")
    ap.add_argument("--warmup-steps", type=int, default=50)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model-name", default="nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16",
                    help="Default matches cipher_plan / cryptarithm_plan convention (cached on home rig).")
    ap.add_argument("--cuda-device", default="2",
                    help="Comma-separated CUDA_VISIBLE_DEVICES value; default 2 (free 4090)")
    args = ap.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Convert JSONL → CSV in a temp file under the output dir for reproducibility
    csv_path = out / "train.csv"
    n = jsonl_to_csv(args.data_jsonl, str(csv_path), args.use_trace)
    print(f"prepared {n} rows → {csv_path}", flush=True)

    cmd = [
        sys.executable, str(SFT_SCRIPT),
        "--model-name", args.model_name,
        "--output-dir", str(out),
        "--train-csv", str(csv_path),
        "--rank", str(args.rank),
        "--lora-alpha", str(args.lora_alpha),
        "--max-seq", str(args.max_seq),
        "--epochs", str(args.epochs),
        "--lr", str(args.lr),
        "--max-steps", str(args.max_steps),
        "--warmup-steps", str(args.warmup_steps),
        "--grad-accum", str(args.grad_accum),
        "--seed", str(args.seed),
        "--metrics-csv", str(out / "metrics.csv"),
    ]
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": args.cuda_device,
        # PCI_BUS_ID makes PyTorch's GPU ordering match nvidia-smi.
        # Without this, FASTEST_FIRST puts 5090s first → CUDA_VISIBLE_DEVICES=5
        # maps to a 5090, not the index-5 4090 we want.
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
    }
    print("invoking:", " ".join(cmd), flush=True)
    print(f"env: CUDA_DEVICE_ORDER=PCI_BUS_ID  CUDA_VISIBLE_DEVICES={args.cuda_device}", flush=True)
    subprocess.check_call(cmd, env=env)


if __name__ == "__main__":
    main()
