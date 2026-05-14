#!/usr/bin/env python3
"""
Tokenizer probe for Nemotron-3-Nano cipher task analysis.
Loads the 30B tokenizer (tokenizer files only, no model weights) and
measures BPE merge behavior on real cipher prompts.

Usage:
    uv run python cipher_plan/scripts/probe_tokenizer.py
    # OR from project root:
    uv run --with transformers python cipher_plan/scripts/probe_tokenizer.py
"""
from __future__ import annotations

import csv
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

MODEL_IDS = [
    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
    "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16",
]

CSV_PATH = Path(__file__).parent.parent / "eval" / "held_out_real.csv"
SAMPLE_N = 10
RANDOM_SEED = 42


def load_tokenizer():
    from transformers import AutoTokenizer

    for mid in MODEL_IDS:
        print(f"Trying tokenizer: {mid}", flush=True)
        try:
            tok = AutoTokenizer.from_pretrained(mid, trust_remote_code=True)
            print(f"Loaded: {mid}", flush=True)
            print(f"  class:          {type(tok).__name__}", flush=True)
            print(f"  vocab_size:     {tok.vocab_size}", flush=True)
            print(f"  model_max_len:  {tok.model_max_length}", flush=True)
            return tok, mid
        except Exception as exc:
            print(f"  FAILED: {exc}", flush=True)
    raise SystemExit("ERROR: Could not load any Nemotron tokenizer.")


def extract_query_ciphertext(prompt: str) -> str:
    """Extract the ciphertext after 'Now, decrypt the following text:'"""
    marker = "Now, decrypt the following text:"
    idx = prompt.find(marker)
    if idx == -1:
        return ""
    return prompt[idx + len(marker) :].strip()


def extract_demo_ciphertexts(prompt: str) -> list[str]:
    """Extract the ciphertext (left side of '->') from each demo line."""
    marker = "Now, decrypt the following text:"
    intro_end = prompt.find(marker)
    demo_block = prompt[:intro_end] if intro_end != -1 else prompt

    # Each demo line: <cipher_words> -> <plain_words>
    demo_ciphers = []
    for line in demo_block.splitlines():
        line = line.strip()
        if " -> " in line:
            cipher_side = line.split(" -> ")[0].strip()
            if cipher_side:
                demo_ciphers.append(cipher_side)
    return demo_ciphers


def space_separate(text: str) -> str:
    """Insert a space between every character, preserving original spaces as double-spaces."""
    return " ".join(list(text))


def token_lengths(tok, text: str) -> list[int]:
    """Return the per-token character length for each token in `text`."""
    tokens = tok.tokenize(text)
    # Strip leading 'Ġ' (space marker used by BPE/sentencepiece in HF)
    return [len(t.replace("Ġ", "").replace("▁", "")) for t in tokens]


def classify_merge_lengths(lengths: list[int]) -> Counter:
    """Bucket token lengths: 1-char, 2-char, 3+-char."""
    c = Counter()
    for l in lengths:
        if l == 1:
            c["1"] += 1
        elif l == 2:
            c["2"] += 1
        else:
            c["3+"] += 1
    return c


def main():
    random.seed(RANDOM_SEED)

    # Load tokenizer
    tok, tok_source = load_tokenizer()
    print()

    # Load cipher prompts
    if not CSV_PATH.exists():
        raise SystemExit(f"ERROR: CSV not found at {CSV_PATH}")

    with open(CSV_PATH, newline="") as f:
        rows = list(csv.DictReader(f))

    sample = random.sample(rows, min(SAMPLE_N, len(rows)))
    print(f"Sampled {len(sample)} prompts from {CSV_PATH.name}")
    print()

    # --- Per-sample measurements ---
    total_tokens_list = []
    query_tokens_list = []
    query_spaced_tokens_list = []
    demo_tokens_list = []  # flat list of per-demo token counts
    merge_counter = Counter()  # aggregate over all query ciphertexts
    first_sample_detail = None  # save one sample for detailed output

    for i, row in enumerate(sample):
        prompt = row["prompt"]
        query_cipher = extract_query_ciphertext(prompt)
        demo_ciphers = extract_demo_ciphertexts(prompt)
        query_spaced = space_separate(query_cipher)

        # Full prompt tokens
        full_ids = tok.encode(prompt, add_special_tokens=False)
        total_tokens_list.append(len(full_ids))

        # Query ciphertext as-is
        q_tokens = tok.tokenize(query_cipher) if query_cipher else []
        query_tokens_list.append(len(q_tokens))

        # Query ciphertext space-separated
        qs_tokens = tok.tokenize(query_spaced) if query_spaced else []
        query_spaced_tokens_list.append(len(qs_tokens))

        # Demo ciphertexts
        for dc in demo_ciphers:
            dc_tokens = tok.tokenize(dc)
            demo_tokens_list.append(len(dc_tokens))
            lengths = token_lengths(tok, dc)
            merge_counter.update(classify_merge_lengths(lengths))

        # Also measure merge lengths on query cipher
        if query_cipher:
            lengths = token_lengths(tok, query_cipher)
            merge_counter.update(classify_merge_lengths(lengths))

        # Save first sample for detailed output
        if first_sample_detail is None and query_cipher:
            first_sample_detail = {
                "id": row.get("id", f"sample_{i}"),
                "query_cipher": query_cipher,
                "query_tokens": q_tokens,
                "query_spaced": query_spaced,
                "query_spaced_tokens": qs_tokens,
                "demo_ciphers": demo_ciphers,
            }

        print(
            f"  [{i+1:2d}] full={len(full_ids):4d} tok  "
            f"query={len(q_tokens):3d}  "
            f"query_spaced={len(qs_tokens):3d}  "
            f"demos={len(demo_ciphers)}"
        )

    # --- Aggregate statistics ---
    def mean(lst):
        return sum(lst) / len(lst) if lst else 0.0

    print()
    print("=" * 60)
    print("AGGREGATE STATISTICS")
    print("=" * 60)
    print(f"Mean total tokens / full prompt:          {mean(total_tokens_list):.1f}")
    print(f"Mean tokens / query ciphertext (as-is):   {mean(query_tokens_list):.1f}")
    print(f"Mean tokens / query ciphertext (spaced):  {mean(query_spaced_tokens_list):.1f}")
    if query_tokens_list and mean(query_tokens_list) > 0:
        multiplier = mean(query_spaced_tokens_list) / mean(query_tokens_list)
        print(f"Space-separation token multiplier:        {multiplier:.2f}x")
    if demo_tokens_list:
        print(f"Mean tokens / demo ciphertext:            {mean(demo_tokens_list):.1f}")

    print()
    print("BPE merge-length distribution (over all cipher strings):")
    total_chars_as_tokens = sum(merge_counter.values())
    for bucket in ["1", "2", "3+"]:
        count = merge_counter.get(bucket, 0)
        pct = 100 * count / total_chars_as_tokens if total_chars_as_tokens else 0
        print(f"  {bucket}-char tokens: {count:4d}  ({pct:.1f}%)")

    # --- Detailed first sample ---
    if first_sample_detail:
        print()
        print("=" * 60)
        print("DETAILED FIRST SAMPLE")
        print("=" * 60)
        print(f"ID: {first_sample_detail['id']}")
        print(f"Query ciphertext: {repr(first_sample_detail['query_cipher'])}")
        print(f"Tokens (as-is)   ({len(first_sample_detail['query_tokens'])}): "
              f"{first_sample_detail['query_tokens']}")
        print(f"Spaced ciphertext: {repr(first_sample_detail['query_spaced'])}")
        print(f"Tokens (spaced)  ({len(first_sample_detail['query_spaced_tokens'])}): "
              f"{first_sample_detail['query_spaced_tokens']}")
        print()
        print("Demo ciphertexts and their tokens:")
        for dc in first_sample_detail["demo_ciphers"]:
            dc_tok = tok.tokenize(dc)
            print(f"  {repr(dc):40s} -> {dc_tok}")

    # --- Write JSON output for downstream use ---
    output = {
        "tokenizer_source": tok_source,
        "tokenizer_class": type(tok).__name__,
        "vocab_size": tok.vocab_size,
        "model_max_length": tok.model_max_length,
        "n_samples": len(sample),
        "mean_total_tokens": round(mean(total_tokens_list), 1),
        "mean_query_cipher_tokens_as_is": round(mean(query_tokens_list), 1),
        "mean_query_cipher_tokens_spaced": round(mean(query_spaced_tokens_list), 1),
        "space_sep_multiplier": round(mean(query_spaced_tokens_list) / mean(query_tokens_list), 2)
        if mean(query_tokens_list) > 0 else None,
        "merge_length_distribution": dict(merge_counter),
        "first_sample_detail": first_sample_detail,
    }
    out_path = Path(__file__).parent / "probe_tokenizer_results.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print()
    print(f"Results written to: {out_path}")


if __name__ == "__main__":
    main()
