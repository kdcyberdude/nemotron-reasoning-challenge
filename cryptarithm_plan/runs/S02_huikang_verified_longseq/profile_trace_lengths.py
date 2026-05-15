# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "transformers"]
# ///
"""Profile training-trace token-length distribution.

Mirrors what crypta.sft_train.run_sft does for tokenization, so the percentiles
we compute here drive the right max_seq pick for the actual training pass.
"""
import json
import sys
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer


MODEL = "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16"
SFT_JSONL = Path("cryptarithm_plan/data/sft/huikang_verified_train.jsonl")
OUT_TXT = Path("cryptarithm_plan/runs/S02_huikang_verified_longseq/trace_length_profile.txt")


def render(tokenizer, messages):
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False, enable_thinking=True
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )


def main() -> int:
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    lens = []
    with SFT_JSONL.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            text = render(tok, row["messages"])
            lens.append(len(tok(text)["input_ids"]))

    a = np.array(lens, dtype=np.int64)
    p50, p90, p95, p99, mx = (
        int(np.percentile(a, 50)),
        int(np.percentile(a, 90)),
        int(np.percentile(a, 95)),
        int(np.percentile(a, 99)),
        int(a.max()),
    )
    mn = int(a.min())
    n = len(a)

    cap = min(((p99 + 255) // 256) * 256, 16384)

    # Truncation rates at candidate caps so the log clearly shows what we are
    # buying with the chosen value.
    trunc_at = {}
    for c in (4096, 6144, 8192, 10240, 12288, 14336, 16384, cap):
        trunc_at[c] = int((a > c).sum())

    print(f"n={n}")
    print(f"min={mn} p50={p50} p90={p90} p95={p95} p99={p99} max={mx}")
    print(f"chosen_max_seq={cap} (ceil(p99/256)*256, capped at 16384)")
    for c, t in sorted(trunc_at.items()):
        pct = 100 * t / n
        print(f"  trunc@{c}={t} ({pct:.2f}%)")

    OUT_TXT.parent.mkdir(parents=True, exist_ok=True)
    with OUT_TXT.open("w") as f:
        f.write(f"# Trace-length profile for {SFT_JSONL}\n")
        f.write(f"# tokenizer: {MODEL}\n")
        f.write(f"# render: apply_chat_template(enable_thinking=True, add_generation_prompt=False)\n")
        f.write(f"n={n}\n")
        f.write(f"min={mn}\n")
        f.write(f"p50={p50}\n")
        f.write(f"p90={p90}\n")
        f.write(f"p95={p95}\n")
        f.write(f"p99={p99}\n")
        f.write(f"max={mx}\n")
        f.write(f"chosen_max_seq={cap}\n")
        f.write("# truncation rate by cap (count of rows whose token length > cap)\n")
        for c, t in sorted(trunc_at.items()):
            pct = 100 * t / n
            f.write(f"trunc@{c}={t}  ({pct:.2f}%)\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
