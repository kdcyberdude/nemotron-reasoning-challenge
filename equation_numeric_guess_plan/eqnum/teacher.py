"""Generate CoT traces with a local teacher model (vLLM-backed).

Defaults to Qwen3-Next-80B-A3B-Thinking AWQ-4bit (best math reasoning that
fits on the home rig at TP=2 on 5090s). DeepSeek-R1-Distill-Qwen-32B AWQ-4bit
is the documented fallback when only a single 24 GB 4090 is available.

Targets real train.csv puzzles by default (rejection-sample on gold answer).
Synthetic puzzles can also be passed; the interface is the same.

Robustness (added 2026-05-15 after JOB-002 silent crash):
- Processes puzzles in chunks (default 10) so partial progress survives a crash.
- Default max_num_seqs=2 — honest concurrency budget for a 32B INT4 model on
  a 24 GB 4090, where KV cache after weights is ~6.6k tokens and max_model_len
  is 4096 (so peak demand at concurrency N = 4096*N tokens).
- Writes JSONL line-by-line as each chunk completes; existing outfile is
  appended-to if it exists, with already-seen ids skipped (resume support).
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from .score import extract_boxed
from .verifier import is_correct


_DEFAULT_TEACHER_MODEL = "cyankiwi/Qwen3-Next-80B-A3B-Thinking-AWQ-4bit"
_FALLBACK_TEACHER_MODEL = "Valdemardi/DeepSeek-R1-Distill-Qwen-32B-AWQ"


@dataclass
class TeacherConfig:
    max_new_tokens: int = 2048
    temperature: float = 0.6
    top_p: float = 0.95
    reject_wrong: bool = True
    chunk_size: int = 10        # incremental flush granularity


def vllm_teacher_backend(
    model_id: str = _DEFAULT_TEACHER_MODEL,
    tensor_parallel_size: int = 1,
    gpu_memory_utilization: float = 0.92,
    max_model_len: int | None = 4096,
    max_num_seqs: int = 2,
):
    """Construct a vLLM-backed teacher generator.

    Defaults tuned for a 32B INT4 model on a single 24 GB 4090:
    - 0.92 utilisation leaves a small safety margin after ~18 GB weights.
    - max_model_len 4096 caps KV cache at <2 GB.
    - max_num_seqs 2 keeps peak KV demand at 8192 tokens, well below the
      ~6624 tokens available (observed in JOB-002's vLLM init logs).
      JOB-002 v1 had max_num_seqs=16 (10× oversubscribed) and silently
      crashed at 46/100 puzzles.
    """
    from vllm import LLM, SamplingParams

    kwargs = {
        "model": model_id,
        "tensor_parallel_size": tensor_parallel_size,
        "gpu_memory_utilization": gpu_memory_utilization,
        "trust_remote_code": True,
        "max_num_seqs": max_num_seqs,
    }
    if max_model_len:
        kwargs["max_model_len"] = max_model_len
    llm = LLM(**kwargs)

    def _call(prompts, max_new_tokens=2048, temperature=0.6, top_p=0.95):
        sp = SamplingParams(max_tokens=max_new_tokens, temperature=temperature, top_p=top_p)
        outs = llm.generate(prompts, sp)
        return [o.outputs[0].text for o in outs]
    return _call


def _existing_ids(out_path: str) -> set[str]:
    """Read out_path (if it exists) and return the set of ids already processed."""
    p = Path(out_path)
    if not p.exists():
        return set()
    ids: set[str] = set()
    with open(p) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                ids.add(json.loads(line)["id"])
            except (json.JSONDecodeError, KeyError):
                continue
    return ids


def generate_traces(
    puzzles: Iterable[dict],
    out_path: str,
    backend_fn: Callable[..., list[str]],
    cfg: TeacherConfig = TeacherConfig(),
) -> dict:
    """Run teacher on each puzzle in chunks of cfg.chunk_size; write incrementally.

    If `out_path` already exists, puzzles with already-processed ids are
    skipped (resume support). Output mode is append.
    """
    puzzles = list(puzzles)
    seen = _existing_ids(out_path)
    pending = [p for p in puzzles if p["id"] not in seen]

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    n_accepted_new = 0
    n_processed = 0

    with open(out_path, "a") as f:
        for chunk_start in range(0, len(pending), cfg.chunk_size):
            chunk = pending[chunk_start:chunk_start + cfg.chunk_size]
            completions = backend_fn(
                [p["prompt"] for p in chunk],
                max_new_tokens=cfg.max_new_tokens,
                temperature=cfg.temperature,
                top_p=cfg.top_p,
            )
            for puzzle, completion in zip(chunk, completions):
                n_processed += 1
                boxed = extract_boxed(completion) or ""
                ok = is_correct(boxed, puzzle["answer"])
                if cfg.reject_wrong and not ok:
                    continue
                f.write(json.dumps({
                    "id": puzzle["id"],
                    "prompt": puzzle["prompt"],
                    "gold": puzzle["answer"],
                    "trace": completion,
                    "pred": boxed,
                    "correct": ok,
                }) + "\n")
                n_accepted_new += 1
            f.flush()
            print(
                f"[teacher] chunk {chunk_start//cfg.chunk_size + 1}: "
                f"processed {n_processed}/{len(pending)} (this run), "
                f"accepted {n_accepted_new} so far; "
                f"already-cached {len(seen)} from prior runs",
                flush=True,
            )

    return {
        "n_total_input": len(puzzles),
        "n_already_cached": len(seen),
        "n_processed_this_run": n_processed,
        "n_accepted_this_run": n_accepted_new,
        "n_total_in_outfile": len(_existing_ids(out_path)),
    }


def _apply_qwen3_thinking_template(prompt: str, tokenizer) -> str:
    """Wrap a raw puzzle prompt in Qwen3's chat template with thinking enabled."""
    messages = [{"role": "user", "content": prompt}]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )


def _apply_chat_template(prompt: str, tokenizer) -> str:
    """Wrap a raw puzzle prompt in the model's standard chat template (no Qwen3-specific flags).
    Works with DeepSeek-R1-Distill and other instruct-tuned models."""
    messages = [{"role": "user", "content": prompt}]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--puzzles", required=True, help="JSONL with id/prompt/answer")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=_DEFAULT_TEACHER_MODEL)
    ap.add_argument("--tensor-parallel-size", type=int, default=1)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    ap.add_argument("--max-num-seqs", type=int, default=2,
                    help="vLLM concurrent sequence cap. Default 2 fits a 32B INT4 on a 24 GB 4090.")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--chunk-size", type=int, default=10,
                    help="JSONL flush granularity — survives mid-run crashes")
    ap.add_argument("--no-reject", action="store_true",
                    help="Keep all traces (do NOT filter by correctness).")
    ap.add_argument("--thinking", action="store_true",
                    help="Apply Qwen3 chat template with enable_thinking=True before inference.")
    ap.add_argument("--chat", action="store_true",
                    help="Apply model's standard chat template (for DeepSeek-R1-Distill and similar).")
    args = ap.parse_args()

    puzzles = [json.loads(line) for line in open(args.puzzles)]

    if args.thinking:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        for p in puzzles:
            p["prompt"] = _apply_qwen3_thinking_template(p["prompt"], tok)
        print(f"Applied Qwen3 thinking template to {len(puzzles)} prompts.")
        print(f"Sample prompt[:200]: {puzzles[0]['prompt'][:200]}")
    elif args.chat:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        for p in puzzles:
            p["prompt"] = _apply_chat_template(p["prompt"], tok)
        print(f"Applied chat template to {len(puzzles)} prompts.")
        print(f"Sample prompt[:200]: {puzzles[0]['prompt'][:200]}")

    backend = vllm_teacher_backend(
        model_id=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_seqs=args.max_num_seqs,
    )
    cfg = TeacherConfig(
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        reject_wrong=not args.no_reject,
        chunk_size=args.chunk_size,
    )
    stats = generate_traces(puzzles, args.out, backend, cfg)
    accept_rate = (stats["n_accepted_this_run"] / max(stats["n_processed_this_run"], 1))
    total_in_outfile = stats["n_total_in_outfile"]
    print(
        f"teacher traces (this run): "
        f"accepted {stats['n_accepted_this_run']}/{stats['n_processed_this_run']} "
        f"({accept_rate:.1%}); "
        f"total in outfile: {total_in_outfile}; "
        f"already-cached at start: {stats['n_already_cached']} "
        f"→ {args.out}"
    )


if __name__ == "__main__":
    main()
