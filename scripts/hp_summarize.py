#!/usr/bin/env python3
"""Aggregate runs under runs/sft-hyperparam-search/ into a results.md table.

Usage: python scripts/hp_summarize.py <search_dir>
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
from typing import Any


def _read_metrics(path: str) -> list[dict[str, float]]:
    if not os.path.isfile(path):
        return []
    out: list[dict[str, float]] = []
    with open(path) as f:
        for row in csv.DictReader(f):
            try:
                out.append(
                    {
                        "step": int(float(row["step"])),
                        "loss": float(row["loss"]),
                        "lr": float(row["lr"]),
                        "step_seconds": float(row["step_seconds"]),
                        "peak_mem_gib_all_gpus": float(row["peak_mem_gib_all_gpus"]),
                    }
                )
            except (KeyError, ValueError):
                continue
    return out


def _read_gpu(path: str) -> dict[int, dict[str, float]]:
    """Return per-GPU stats: mean util_pct, max mem_used_mib."""
    if not os.path.isfile(path):
        return {}
    by_gpu: dict[int, list[tuple[float, float]]] = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            try:
                gi = int(row["gpu_index"])
                util = float(row["util_pct"])
                mem = float(row["mem_used_mib"])
            except (KeyError, ValueError):
                continue
            by_gpu.setdefault(gi, []).append((util, mem))
    out: dict[int, dict[str, float]] = {}
    for gi, samples in by_gpu.items():
        utils = [u for u, _ in samples]
        mems = [m for _, m in samples]
        out[gi] = {
            "mean_util_pct": sum(utils) / len(utils) if utils else 0.0,
            "max_mem_mib": max(mems) if mems else 0.0,
        }
    return out


def _crashed(train_log: str) -> str | None:
    if not os.path.isfile(train_log):
        return None
    try:
        with open(train_log, errors="replace") as f:
            tail = f.read()[-8000:]
    except OSError:
        return None
    for pat in [
        r"out of memory",
        r"OutOfMemoryError",
        r"CUDA error",
        r"Traceback \(most recent call last\):",
        r"Killed",
        r"AssertionError",
        r"RuntimeError",
    ]:
        if re.search(pat, tail):
            # Try to extract a short signature
            m = re.search(r"(?:Error|Exception|RuntimeError|AssertionError)[^\n]*", tail)
            return (m.group(0) if m else pat)[:200]
    return None


def _summarize_run(run_dir: str) -> dict[str, Any] | None:
    cfg_path = os.path.join(run_dir, "config.json")
    if not os.path.isfile(cfg_path):
        return None
    with open(cfg_path) as f:
        cfg = json.load(f)
    metrics = _read_metrics(os.path.join(run_dir, "metrics.csv"))
    gpu = _read_gpu(os.path.join(run_dir, "gpu.csv"))
    err = _crashed(os.path.join(run_dir, "train.log"))

    finished = None
    fp = os.path.join(run_dir, "finished_at.txt")
    if os.path.isfile(fp):
        with open(fp) as f:
            finished = f.read().strip()

    exit_code = None
    ep = os.path.join(run_dir, "exit_code.txt")
    if os.path.isfile(ep):
        with open(ep) as f:
            txt = f.read().strip()
        m = re.search(r"exit_code=(-?\d+)", txt)
        if m:
            exit_code = int(m.group(1))

    n_steps = len(metrics)
    final_loss = metrics[-1]["loss"] if metrics else None
    loss_at_10 = next((m["loss"] for m in metrics if m["step"] >= 10), None)
    loss_at_25 = next((m["loss"] for m in metrics if m["step"] >= 25), None)
    loss_at_50 = next((m["loss"] for m in metrics if m["step"] >= 50), None)
    # Step at which loss first drops below 0.01 (effectively converged for degenerate corpus)
    converged_step = next((m["step"] for m in metrics if m["loss"] < 0.01), None)

    # Mean step time excluding first 3 (warmup)
    if len(metrics) > 3:
        warm_excluded = metrics[3:]
        mean_step = sum(m["step_seconds"] for m in warm_excluded) / len(warm_excluded)
    elif metrics:
        mean_step = metrics[-1]["step_seconds"]
    else:
        mean_step = None

    peak_mem = max((m["peak_mem_gib_all_gpus"] for m in metrics), default=None)

    if gpu:
        utils = [v["mean_util_pct"] for v in gpu.values()]
        mean_util = sum(utils) / len(utils)
        min_util = min(utils)
        max_util = max(utils)
    else:
        mean_util = min_util = max_util = None

    return {
        "config": cfg,
        "n_steps": n_steps,
        "final_loss": final_loss,
        "loss_at_10": loss_at_10,
        "loss_at_25": loss_at_25,
        "loss_at_50": loss_at_50,
        "converged_step": converged_step,
        "mean_step_s": mean_step,
        "peak_mem_gib": peak_mem,
        "mean_gpu_util_pct": mean_util,
        "min_gpu_util_pct": min_util,
        "max_gpu_util_pct": max_util,
        "per_gpu": gpu,
        "exit_code": exit_code,
        "finished_at": finished,
        "error": err,
    }


def _fmt(x: Any, kind: str = "") -> str:
    if x is None:
        return "—"
    if kind == "float2":
        return f"{x:.2f}"
    if kind == "float4":
        return f"{x:.4f}"
    if kind == "int":
        return str(int(x))
    return str(x)


def render(search_dir: str) -> str:
    runs = []
    for name in sorted(os.listdir(search_dir)):
        full = os.path.join(search_dir, name)
        if not os.path.isdir(full):
            continue
        s = _summarize_run(full)
        if s is None:
            continue
        s["name"] = name
        runs.append(s)

    # Sort by final_loss ascending (None at end)
    runs.sort(key=lambda r: (r["final_loss"] is None, r["final_loss"] if r["final_loss"] is not None else 0.0))

    lines: list[str] = []
    lines.append("# Nemotron-3-Nano-30B-A3B SFT Hyperparameter Search Results")
    lines.append("")
    lines.append(f"Updated: {os.popen('date -u +%Y-%m-%dT%H:%M:%SZ').read().strip()}")
    lines.append(f"Total runs: {len(runs)}")
    lines.append("")
    lines.append("## Summary (sorted by final loss, lower is better)")
    lines.append("")
    lines.append(
        "| Run | r | α | LR | Sched | Warm | Opt | MAX_SEQ | Steps | Final loss | "
        "Loss@10 | Loss@25 | Loss@50 | Conv step | Step s | Peak GB | Mean util % | Status |"
    )
    lines.append(
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"
    )
    for r in runs:
        c = r["config"]
        status = "OK"
        if r["exit_code"] not in (None, 0):
            status = f"exit={r['exit_code']}"
        if r["error"]:
            status = (status + " | " + r["error"])[:60]
        lines.append(
            "| {name} | {r} | {a} | {lr} | {sched} | {warm} | {opt} | {ms} | {steps} | "
            "{final} | {l10} | {l25} | {l50} | {conv} | {sstep} | {pm} | {util} | {st} |".format(
                name=r["name"],
                r=c.get("lora_r"),
                a=c.get("lora_alpha"),
                lr=c.get("learning_rate"),
                sched=c.get("lr_scheduler"),
                warm=c.get("warmup_steps"),
                opt=c.get("optimizer"),
                ms=c.get("max_seq"),
                steps=r["n_steps"],
                final=_fmt(r["final_loss"], "float4"),
                l10=_fmt(r["loss_at_10"], "float4"),
                l25=_fmt(r["loss_at_25"], "float4"),
                l50=_fmt(r["loss_at_50"], "float4"),
                conv=_fmt(r["converged_step"], "int"),
                sstep=_fmt(r["mean_step_s"], "float2"),
                pm=_fmt(r["peak_mem_gib"], "float2"),
                util=_fmt(r["mean_gpu_util_pct"], "float2"),
                st=status,
            )
        )

    lines.append("")
    lines.append("## Per-run details")
    lines.append("")
    for r in runs:
        c = r["config"]
        lines.append(f"### {r['name']}")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(c, indent=2))
        lines.append("```")
        lines.append("")
        lines.append(f"- final_loss: {_fmt(r['final_loss'], 'float4')}, "
                     f"converged@step: {_fmt(r['converged_step'], 'int')}, "
                     f"steps: {r['n_steps']}")
        lines.append(f"- mean step: {_fmt(r['mean_step_s'], 'float2')} s, "
                     f"peak GB: {_fmt(r['peak_mem_gib'], 'float2')}")
        if r["per_gpu"]:
            gpu_str = ", ".join(
                f"gpu{gi}: util={v['mean_util_pct']:.1f}% mem={v['max_mem_mib']:.0f}MiB"
                for gi, v in sorted(r["per_gpu"].items())
            )
            lines.append(f"- {gpu_str}")
        if r["error"]:
            lines.append(f"- ERROR: `{r['error']}`")
        lines.append("")

    return "\n".join(lines) + "\n"


def main() -> None:
    if len(sys.argv) < 2:
        print("usage: hp_summarize.py <search_dir>", file=sys.stderr)
        sys.exit(2)
    search = sys.argv[1]
    out = render(search)
    out_path = os.path.join(search, "results.md")
    with open(out_path, "w") as f:
        f.write(out)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
