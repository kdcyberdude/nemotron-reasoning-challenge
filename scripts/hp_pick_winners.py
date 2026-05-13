#!/usr/bin/env python3
"""Inspect runs under runs/sft-hyperparam-search/ and pick winners for next phase.

Usage:
  python scripts/hp_pick_winners.py <search_dir> --prefix s --top 3
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from typing import Any


def _read_metrics(path: str) -> list[dict[str, float]]:
    if not os.path.isfile(path):
        return []
    out: list[dict[str, float]] = []
    with open(path) as f:
        for row in csv.DictReader(f):
            try:
                out.append({"step": int(float(row["step"])), "loss": float(row["loss"])})
            except (KeyError, ValueError):
                continue
    return out


def _summary(run_dir: str) -> dict[str, Any] | None:
    cfg_path = os.path.join(run_dir, "config.json")
    if not os.path.isfile(cfg_path):
        return None
    with open(cfg_path) as f:
        cfg = json.load(f)
    metrics = _read_metrics(os.path.join(run_dir, "metrics.csv"))
    if not metrics:
        return None
    final = metrics[-1]["loss"]
    # any NaN/inf?
    bad = any((m["loss"] != m["loss"]) or m["loss"] > 1e6 for m in metrics)
    # check monotonicity over last half — proxy for "stable downward"
    half = metrics[len(metrics) // 2 :]
    last_half_decrease = (half[0]["loss"] - half[-1]["loss"]) if half else 0.0
    # area under loss curve
    area = sum(m["loss"] for m in metrics)
    return {
        "name": os.path.basename(run_dir.rstrip("/")),
        "config": cfg,
        "final_loss": final,
        "n_steps": len(metrics),
        "stable": not bad,
        "last_half_decrease": last_half_decrease,
        "area": area,
        "loss_at_30": next((m["loss"] for m in metrics if m["step"] >= 30), final),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("search_dir")
    ap.add_argument("--prefix", default="s", help="prefix filter for run dirs (s=screening, k=rank, i=infra)")
    ap.add_argument("--top", type=int, default=3)
    args = ap.parse_args()

    runs = []
    for name in sorted(os.listdir(args.search_dir)):
        if not name.startswith(args.prefix):
            continue
        full = os.path.join(args.search_dir, name)
        if not os.path.isdir(full):
            continue
        s = _summary(full)
        if s is None:
            continue
        runs.append(s)

    # Filter stable runs, sort by final loss
    stable = [r for r in runs if r["stable"]]
    unstable = [r for r in runs if not r["stable"]]
    stable.sort(key=lambda r: r["final_loss"])

    print(f"\n=== {len(runs)} runs with prefix '{args.prefix}', {len(stable)} stable ===\n")
    print(f"{'Rank':<5} {'Name':<55} {'r':<5} {'a':<5} {'LR':<8} {'Sched':<10} {'Opt':<14} {'Final':<10} {'Δ½':<10} {'Steps':<6}")
    for i, r in enumerate(stable, 1):
        c = r["config"]
        print(f"{i:<5} {r['name']:<55} {c.get('lora_r'):<5} {c.get('lora_alpha'):<5} "
              f"{c.get('learning_rate'):<8} {c.get('lr_scheduler'):<10} {c.get('optimizer'):<14} "
              f"{r['final_loss']:<10.4f} {r['last_half_decrease']:<10.4f} {r['n_steps']:<6}")

    if unstable:
        print(f"\n--- {len(unstable)} unstable / NaN runs ---")
        for r in unstable:
            print(f"  {r['name']}: final={r['final_loss']}")

    print(f"\n=== Top {args.top} by final loss (stable only) ===")
    for r in stable[: args.top]:
        c = r["config"]
        line = (
            f"name={r['name']} r={c.get('lora_r')} a={c.get('lora_alpha')} "
            f"lr={c.get('learning_rate')} sched={c.get('lr_scheduler')} "
            f"warm={c.get('warmup_steps')} opt={c.get('optimizer')} "
            f"gc={c.get('gradient_checkpointing')} attn={c.get('attn')} mem={c.get('max_memory_gib')} "
            f"final={r['final_loss']:.4f}"
        )
        print(line)


if __name__ == "__main__":
    main()
