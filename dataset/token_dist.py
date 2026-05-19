#!/usr/bin/env python3
"""
Token-count distribution for bit-manipulation training sequences.

Builds the full ChatML sequence (user prompt + <think> reasoning + boxed answer)
for every record in reasoning_bit_manipulation.jsonl, tokenizes with the
Nemotron-Cascade-2-30B-A3B tokenizer, and plots the distribution.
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

# ── Config ────────────────────────────────────────────────────────────────────

DATA   = Path(__file__).parent / "reasoning_bit_manipulation.jsonl"
MODEL  = "nvidia/Nemotron-Cascade-2-30B-A3B"
OUT    = Path(__file__).parent / "token_distribution.png"

# ── Build ChatML sequence via apply_chat_template ────────────────────────────

def split_trace(rec: dict) -> tuple[str, str]:
    """Return (thinking, answer) by splitting reasoning_trace at last \\boxed{ line."""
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


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    print(f"Loading tokenizer: {MODEL}")
    tok = AutoTokenizer.from_pretrained(MODEL)

    print(f"Reading {DATA}")
    records = [json.loads(l) for l in DATA.read_text().splitlines() if l.strip()]
    print(f"  {len(records)} records")

    print("Tokenizing…")
    counts: list[int] = []
    for i, rec in enumerate(records):
        seq   = build_sequence(rec, tok)
        ids   = tok.encode(seq, add_special_tokens=False)
        counts.append(len(ids))
        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{len(records)}", end="\r", flush=True)
    print(f"  {len(records)}/{len(records)} done")

    counts_np = np.array(counts)
    print(f"\nToken-count statistics:")
    print(f"  min    {counts_np.min():>8,}")
    print(f"  p5     {int(np.percentile(counts_np,  5)):>8,}")
    print(f"  p25    {int(np.percentile(counts_np, 25)):>8,}")
    print(f"  median {int(np.median(counts_np)):>8,}")
    print(f"  mean   {counts_np.mean():>8,.0f}")
    print(f"  p75    {int(np.percentile(counts_np, 75)):>8,}")
    print(f"  p95    {int(np.percentile(counts_np, 95)):>8,}")
    print(f"  max    {counts_np.max():>8,}")

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(11, 5.5))
    fig.patch.set_facecolor("#0f1117")
    ax.set_facecolor("#1a1d27")

    n_bins = 60
    n, bins, patches = ax.hist(counts_np, bins=n_bins, color="#6366f1", edgecolor="#0f1117", linewidth=0.4, alpha=0.9)

    # Colour patches by zone: p25-p75 slightly brighter
    p25 = np.percentile(counts_np, 25)
    p75 = np.percentile(counts_np, 75)
    for patch, left in zip(patches, bins[:-1]):
        if p25 <= left <= p75:
            patch.set_facecolor("#818cf8")

    # Reference lines
    vlines = [
        (np.median(counts_np), "#f59e0b", "median"),
        (counts_np.mean(),     "#10b981", "mean"),
        (np.percentile(counts_np,  5), "#94a3b8", "p5"),
        (np.percentile(counts_np, 95), "#94a3b8", "p95"),
    ]
    for val, color, label in vlines:
        ax.axvline(val, color=color, linewidth=1.5, linestyle="--", alpha=0.85)
        ax.text(val + counts_np.max() * 0.005, ax.get_ylim()[1] * 0.92,
                f"{label}\n{int(val):,}", color=color,
                fontsize=8.5, va="top", ha="left", fontfamily="monospace")

    # Formatting
    ax.set_xlabel("Token count per training sequence", color="#e2e8f0", fontsize=12)
    ax.set_ylabel("Number of problems", color="#e2e8f0", fontsize=12)
    ax.set_title(
        f"Token distribution — {len(records)} bit-manipulation training sequences\n"
        f"(ChatML: user prompt + <think> reasoning + boxed answer)",
        color="#e2e8f0", fontsize=13, pad=14,
    )

    ax.tick_params(colors="#8892b0", labelsize=10)
    for spine in ax.spines.values():
        spine.set_edgecolor("#2e3250")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.grid(axis="y", color="#2e3250", linewidth=0.5, alpha=0.6)
    ax.grid(axis="x", color="#2e3250", linewidth=0.3, alpha=0.3)

    # Stats box
    stats_text = (
        f"n = {len(counts_np):,}\n"
        f"min  {counts_np.min():,}\n"
        f"p25  {int(np.percentile(counts_np, 25)):,}\n"
        f"med  {int(np.median(counts_np)):,}\n"
        f"p75  {int(np.percentile(counts_np, 75)):,}\n"
        f"p95  {int(np.percentile(counts_np, 95)):,}\n"
        f"max  {counts_np.max():,}"
    )
    ax.text(
        0.978, 0.97, stats_text,
        transform=ax.transAxes, va="top", ha="right",
        color="#e2e8f0", fontsize=9, fontfamily="monospace",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#22263a", edgecolor="#2e3250", alpha=0.9),
    )

    plt.tight_layout()
    fig.savefig(OUT, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"\nSaved → {OUT}")


if __name__ == "__main__":
    main()
