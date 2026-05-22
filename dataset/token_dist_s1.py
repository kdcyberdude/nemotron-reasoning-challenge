#!/usr/bin/env python3
"""
Token-count distribution comparison: original vs Strategy-1-compressed
bit-manipulation training sequences.

Builds the full ChatML sequence (user prompt + <think> reasoning + boxed answer)
for every record in both files, tokenizes with the Nemotron-Cascade-2-30B-A3B
tokenizer, and plots a side-by-side distribution.

Usage:
  uv run dataset/token_dist_s1.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from transformers import AutoTokenizer

ROOT   = Path(__file__).parent.parent
ORIG   = ROOT / "dataset" / "reasoning_bit_manipulation.jsonl"
S1     = ROOT / "dataset" / "reasoning_bit_manipulation_s1s3.jsonl"
MODEL  = "nvidia/Nemotron-Cascade-2-30B-A3B"
OUT    = ROOT / "dataset" / "token_distribution_s1s3.png"


def split_trace(rec: dict) -> tuple[str, str]:
    trace = (rec.get("reasoning_trace") or "").rstrip()
    lines = trace.split("\n")
    for i in range(len(lines) - 1, -1, -1):
        if lines[i].lstrip().startswith("\\boxed{"):
            return "\n".join(lines[:i]).rstrip(), lines[i]
    return trace, f"\\boxed{{{rec['answer']}}}"


def build_sequence(rec: dict, tok) -> str:
    thinking, answer = split_trace(rec)
    messages = [
        {"role": "system",    "content": ""},
        {"role": "user",      "content": rec["prompt"]},
        {"role": "assistant", "reasoning_content": thinking, "content": answer},
    ]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)


def tokenize_file(path: Path, tok, label: str) -> np.ndarray:
    records = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    print(f"Tokenizing {len(records)} records from {path.name}…")
    counts = []
    for i, rec in enumerate(records):
        seq  = build_sequence(rec, tok)
        ids  = tok.encode(seq, add_special_tokens=False)
        counts.append(len(ids))
        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{len(records)}", end="\r", flush=True)
    print(f"  {len(records)}/{len(records)} done")
    arr = np.array(counts)
    print(f"\n{label} stats:")
    print(f"  min    {arr.min():>8,}")
    print(f"  p25    {int(np.percentile(arr, 25)):>8,}")
    print(f"  median {int(np.median(arr)):>8,}")
    print(f"  mean   {arr.mean():>8,.0f}")
    print(f"  p75    {int(np.percentile(arr, 75)):>8,}")
    print(f"  p90    {int(np.percentile(arr, 90)):>8,}")
    print(f"  p95    {int(np.percentile(arr, 95)):>8,}")
    print(f"  p99    {int(np.percentile(arr, 99)):>8,}")
    print(f"  max    {arr.max():>8,}")
    over7k = (arr > 7000).sum()
    print(f"  >7000  {over7k:>8,}  ({100*over7k/len(arr):.1f}%)")
    print()
    return arr


def main() -> None:
    print(f"Loading tokenizer: {MODEL}")
    tok = AutoTokenizer.from_pretrained(MODEL)

    orig_counts = tokenize_file(ORIG, tok, "ORIGINAL")
    s1_counts   = tokenize_file(S1,   tok, "STRATEGY-1 (compressed)")

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=False)
    fig.patch.set_facecolor("#0f1117")

    LIMIT = 9000
    n_bins = 60
    configs = [
        (axes[0], orig_counts, "#6366f1", "Original",     "token_distribution.png"),
        (axes[1], s1_counts,   "#10b981", "Strategy 1 + 3\n(stride narrative + section boilerplate compressed)", None),
    ]

    for ax, counts, color, title, _ in configs:
        ax.set_facecolor("#1a1d27")
        n, bins, patches = ax.hist(
            np.clip(counts, 0, LIMIT), bins=n_bins,
            color=color, edgecolor="#0f1117", linewidth=0.4, alpha=0.9
        )
        p25 = np.percentile(counts, 25)
        p75 = np.percentile(counts, 75)
        for patch, left in zip(patches, bins[:-1]):
            if p25 <= left <= p75:
                patch.set_facecolor(
                    "#818cf8" if color == "#6366f1" else "#34d399"
                )

        vlines = [
            (np.median(counts), "#f59e0b", "median"),
            (counts.mean(),     "#60a5fa", "mean"),
            (np.percentile(counts,  5), "#94a3b8", "p5"),
            (np.percentile(counts, 95), "#94a3b8", "p95"),
            (7000, "#ef4444", "7 000\nlimit"),
        ]
        for val, vc, label in vlines:
            ax.axvline(val, color=vc, linewidth=1.8 if "limit" in label else 1.4,
                       linestyle="--" if "limit" not in label else "-", alpha=0.9)
            ypos = ax.get_ylim()[1] * 0.94 if "limit" not in label else ax.get_ylim()[1] * 0.50
            ax.text(val + LIMIT * 0.006, ypos,
                    f"{label}\n{int(val):,}", color=vc,
                    fontsize=8, va="top", ha="left", fontfamily="monospace")

        ax.set_xlabel("Token count per training sequence", color="#e2e8f0", fontsize=11)
        ax.set_ylabel("Number of problems", color="#e2e8f0", fontsize=11)
        over7k = (counts > 7000).sum()
        ax.set_title(
            f"{title}\n"
            f"n={len(counts):,}  max={counts.max():,}  median={int(np.median(counts)):,}  "
            f">7k: {over7k} ({100*over7k/len(counts):.1f}%)",
            color="#e2e8f0", fontsize=11, pad=10,
        )
        ax.tick_params(colors="#8892b0", labelsize=9)
        for spine in ax.spines.values():
            spine.set_edgecolor("#2e3250")
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
        ax.grid(axis="y", color="#2e3250", linewidth=0.5, alpha=0.6)
        ax.grid(axis="x", color="#2e3250", linewidth=0.3, alpha=0.3)

        stats_text = (
            f"min   {counts.min():,}\n"
            f"p25   {int(np.percentile(counts, 25)):,}\n"
            f"med   {int(np.median(counts)):,}\n"
            f"p75   {int(np.percentile(counts, 75)):,}\n"
            f"p95   {int(np.percentile(counts, 95)):,}\n"
            f"max   {counts.max():,}\n"
            f">7k   {over7k} ({100*over7k/len(counts):.0f}%)"
        )
        ax.text(
            0.978, 0.97, stats_text,
            transform=ax.transAxes, va="top", ha="right",
            color="#e2e8f0", fontsize=8.5, fontfamily="monospace",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#22263a",
                      edgecolor="#2e3250", alpha=0.9),
        )

    fig.suptitle(
        "Bit-manipulation training sequence token counts — Original vs Strategy 1+3",
        color="#e2e8f0", fontsize=13, y=1.01
    )
    plt.tight_layout()
    fig.savefig(OUT, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"Saved → {OUT}")


if __name__ == "__main__":
    main()
