"""Char-separated format inference — Axis 2 tokenization test.

Motivation: substitution cipher operates at character level. Current tokenization
merges "fnaogwb" into sub-tokens, obscuring individual letter substitutions.
Character-separated format ("f n a o g w b -> w a t c h e s") makes each letter
a distinct token, making the σ-mapping more explicit to the model.

This script is identical to run_inference.py except it transforms the prompt:
  - cipher word chars: add spaces between letters  ("fnaogwb" → "f n a o g w b")
  - plaintext word chars: add spaces between letters ("watches" → "w a t c h e s")

Usage: same args as run_inference.py, auto-detects if prompts need transformation.

The transformation is applied to the demo pairs and the query cipher text,
but NOT to the surrounding template text (header and "Now, decrypt..." line).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def spaceout(word: str) -> str:
    """Insert spaces between every character of a word."""
    return " ".join(word)


def transform_demo_line(line: str) -> str:
    """Transform 'cipher_phrase -> plain_phrase' to char-separated form.

    Only transforms the cipher and plain word tokens, not the arrow.
    """
    if " -> " not in line:
        return line
    cipher_part, plain_part = line.split(" -> ", 1)
    cipher_sp = " ".join(spaceout(w) for w in cipher_part.split())
    plain_sp = " ".join(spaceout(w) for w in plain_part.split())
    return f"{cipher_sp} -> {plain_sp}"


def transform_query_line(line: str) -> str:
    """Transform 'Now, decrypt the following text: cipher_text' to char-separated."""
    prefix = "Now, decrypt the following text: "
    if not line.startswith(prefix):
        return line
    cipher_text = line[len(prefix):]
    cipher_sp = " ".join(spaceout(w) for w in cipher_text.split())
    return f"{prefix}{cipher_sp}"


def transform_prompt(prompt: str) -> str:
    """Convert a standard cipher prompt to character-separated format."""
    lines = prompt.split("\n")
    out = []
    for line in lines:
        if " -> " in line:
            out.append(transform_demo_line(line))
        elif line.startswith("Now, decrypt the following text: "):
            out.append(transform_query_line(line))
        else:
            out.append(line)
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--eval-set", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--max-new-tokens", type=int, default=7680)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--max-model-len", type=int, default=10000)
    args = ap.parse_args()

    # Import vLLM lazily to avoid long import at top
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    df = pd.read_csv(args.eval_set)

    lora_kwargs: dict = {}
    if args.adapter:
        lora_kwargs = {"enable_lora": True, "max_lora_rank": 64}

    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        **lora_kwargs,
    )

    sampling_params = SamplingParams(
        temperature=args.temperature,
        max_tokens=args.max_new_tokens,
    )

    lora_request = None
    if args.adapter:
        lora_request = LoRARequest("cipher_adapter", 1, args.adapter)

    # Build prompts
    prompts = []
    for _, row in df.iterrows():
        raw_prompt = row["prompt"]
        transformed = transform_prompt(raw_prompt)
        # Wrap in chat template (same as run_inference.py)
        messages = [{"role": "user", "content": transformed}]
        # Format as chat
        chat_text = f"<|im_start|>user\n{transformed}<|im_end|>\n<|im_start|>assistant\n"
        prompts.append(chat_text)

    from tqdm import tqdm
    outputs = llm.generate(prompts, sampling_params, lora_request=lora_request,
                           use_tqdm=True)

    predictions = []
    for (_, row), output in zip(df.iterrows(), outputs):
        pred_text = output.outputs[0].text
        predictions.append({
            "id": str(row.get("id", row.name)),
            "prediction": pred_text,
            "answer": str(row["answer"]),
        })

    # Score
    import re as _re
    correct = sum(
        1 for p in predictions
        if (m := _re.search(r"\\boxed\{([^}]+)\}", p["prediction"]))
        and m.group(1).strip().lower() == p["answer"].lower()
    )
    total = len(predictions)
    print(f"Accuracy: {correct/total:.4f}  ({correct}/{total})")

    result = {
        "model": args.model,
        "adapter": args.adapter,
        "eval_set": str(args.eval_set),
        "format": "char_separated",
        "predictions": predictions,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        json.dump(result, f, indent=2)
    print(f"Wrote {total} predictions to {args.output}")


if __name__ == "__main__":
    main()
