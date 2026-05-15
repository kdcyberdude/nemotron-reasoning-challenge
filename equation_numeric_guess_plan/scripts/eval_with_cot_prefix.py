"""Wrap each prompt in a split CSV with a CoT prefix, then run eval.

Used by Axis 02 (CoT structure) to test pure prompt-engineering CoT
effect without any training.
"""
from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVAL_MOD = "equation_numeric_guess_plan.eqnum.eval"


def wrap_csv(in_csv: str, out_csv: str, prefix: str) -> int:
    n = 0
    with open(in_csv) as fin, open(out_csv, "w", newline="") as fout:
        reader = csv.DictReader(fin)
        writer = csv.DictWriter(fout, fieldnames=reader.fieldnames)
        writer.writeheader()
        for row in reader:
            row = {**row, "prompt": prefix + "\n\n" + row["prompt"]}
            writer.writerow(row)
            n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--prefix-file", required=True, help="Path to a text file whose contents are prepended to each prompt")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--exp-id", required=True)
    ap.add_argument("--model", default="nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8")
    ap.add_argument("--backend", default="vllm")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    args = ap.parse_args()

    prefix = Path(args.prefix_file).read_text()
    out_dir = Path(args.out_json).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    wrapped = out_dir / "wrapped_split.csv"
    n = wrap_csv(args.split, str(wrapped), prefix)
    print(f"wrapped {n} prompts → {wrapped}", flush=True)

    cmd = [
        sys.executable, "-m", EVAL_MOD,
        "--split", str(wrapped),
        "--out", args.out_json,
        "--exp-id", args.exp_id,
        "--model", args.model,
        "--backend", args.backend,
        "--temperature", str(args.temperature),
        "--max-new-tokens", str(args.max_new_tokens),
    ]
    print("invoking:", " ".join(cmd), flush=True)
    subprocess.check_call(cmd)


if __name__ == "__main__":
    main()
