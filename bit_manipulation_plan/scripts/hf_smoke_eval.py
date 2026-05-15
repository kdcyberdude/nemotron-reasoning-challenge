"""Direct HuggingFace+PEFT inference smoke test on 5 held-out puzzles.

Isolates vLLM from the picture: if HF+PEFT produces huikang-style output, the
JOB-200 inference issue is vLLM-side (Punica/LoRA loading for Nemotron-H).
If HF+PEFT also produces rambling, the SFT didn't adapt enough Mamba layers
and we need to re-train with broader target_modules (in_proj, out_proj, lm_head).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--eval-set", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--max-new-tokens", type=int, default=5120)
    ap.add_argument("--gpu-id", type=int, default=-1)
    args = ap.parse_args()

    import os
    if args.gpu_id >= 0:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu_id))

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    BOXED_SUFFIX = (
        "\nPlease put your final answer inside `\\boxed{}`. "
        "For example: `\\boxed{your answer}`"
    )

    print(f"Loading base model + adapter from {args.adapter}")
    base_id = "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16"
    tokenizer = AutoTokenizer.from_pretrained(base_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(
        base_id,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map={"": 0},
        use_mamba_kernels=False,
    )
    model = PeftModel.from_pretrained(base_model, str(args.adapter))
    model.eval()
    model = model.merge_and_unload() if hasattr(model, "merge_and_unload") else model
    print("Model loaded; running inference on first 5 puzzles ...")

    rows = list(csv.DictReader(args.eval_set.open()))[: args.limit]

    for i, row in enumerate(rows):
        user_text = row["prompt"] + BOXED_SUFFIX
        messages = [{"role": "user", "content": user_text}]
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        inputs = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                temperature=1.0,
                top_p=1.0,
                pad_token_id=tokenizer.pad_token_id,
                use_cache=False,  # safer for Nemotron-H
            )
        gen_ids = output_ids[0][inputs["input_ids"].shape[1]:]
        gen = tokenizer.decode(gen_ids, skip_special_tokens=True)

        # extract boxed
        import re
        m = re.findall(r"\\boxed\{\s*([01]{8})\s*\}", gen)
        extracted = m[-1] if m else None
        ok = extracted == row["answer"]

        print(f"\n=== Example {i+1}: id={row['id']} ===")
        print(f"  expected: {row['answer']}")
        print(f"  extracted: {extracted!r}  ok={ok}")
        print(f"  Generated trace (last 800 chars):")
        print(gen[-800:])


if __name__ == "__main__":
    main()
