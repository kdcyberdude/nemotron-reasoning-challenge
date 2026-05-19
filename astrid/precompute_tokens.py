#!/usr/bin/env python3
"""
Pre-compute token counts for all problems that have reasoning traces.
Writes dataset/token_counts.json  →  {problem_id: token_count, ...}

Run once (or after regenerating reasoning traces):
  uv run astrid/precompute_tokens.py
"""
from __future__ import annotations
import json
from pathlib import Path

ROOT     = Path(__file__).parent.parent
DATA     = ROOT / "dataset" / "reasoning_bit_manipulation.jsonl"
OUT      = ROOT / "dataset" / "token_counts.json"
MODEL    = "nvidia/Nemotron-Cascade-2-30B-A3B"


def split_trace(rec: dict) -> tuple[str, str]:
    trace = (rec.get("reasoning_trace") or "").rstrip()
    lines = trace.split("\n")
    for i in range(len(lines) - 1, -1, -1):
        if lines[i].lstrip().startswith("\\boxed{"):
            return "\n".join(lines[:i]).rstrip(), lines[i]
    return trace, f"\\boxed{{{rec['answer']}}}"


def main() -> None:
    from transformers import AutoTokenizer
    print(f"Loading tokenizer: {MODEL}")
    tok = AutoTokenizer.from_pretrained(MODEL)

    records = [json.loads(l) for l in DATA.read_text().splitlines() if l.strip()]
    print(f"Tokenizing {len(records)} records…")

    counts: dict[str, int] = {}
    for i, rec in enumerate(records):
        thinking, answer = split_trace(rec)
        messages = [
            {"role": "system",    "content": ""},
            {"role": "user",      "content": rec["prompt"]},
            {"role": "assistant", "reasoning_content": thinking, "content": answer},
        ]
        seq  = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        ids  = tok.encode(seq, add_special_tokens=False)
        counts[rec["id"]] = len(ids)
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(records)}", end="\r", flush=True)

    print(f"\nWriting {OUT}")
    OUT.write_text(json.dumps(counts))
    print(f"Done — {len(counts)} entries")


if __name__ == "__main__":
    main()
